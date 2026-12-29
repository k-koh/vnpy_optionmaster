from datetime import datetime, timedelta
from collections import Counter, deque
from types import SimpleNamespace
import bisect
import copy
import os
import re
import math
import pyqtgraph as pg
from typing import cast

from vnpy.trader.ui import QtWidgets, QtCore, QtGui
from vnpy.trader.event import EVENT_TIMER, EVENT_TICK
from vnpy.trader.constant import Exchange, Interval, OptionPrevIvType
from vnpy.trader.database import DB_TZ, get_database, BaseDatabase
from vnpy.trader.object import BarData

from vnpy.trader.utility import (
    bar_time_text, jpx_market_open, jpx_session_key, load_json, save_json,
)

from ..base import PortfolioData, OptionData, PreviousDayOptionData, ChainData, UnderlyingData
from ..engine import OptionEngine, Event, EventEngine
from ..time import ANNUAL_DAYS


import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')                    # noqa
import matplotlib.pyplot as plt             # noqa
from scipy.special import ndtr               # noqa
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # noqa
from matplotlib.figure import Figure        # noqa
from matplotlib.transforms import offset_copy  # noqa
from matplotlib.patches import Patch, Rectangle        # noqa
from matplotlib.lines import Line2D                   # noqa
from matplotlib.patheffects import withStroke         # noqa
from matplotlib.collections import (                   # noqa
    LineCollection, PolyCollection, EllipseCollection,
)
from matplotlib.colors import to_rgba                 # noqa
from matplotlib.transforms import blended_transform_factory  # noqa
import matplotlib.ticker                   # noqa
from mpl_toolkits.mplot3d import Axes3D     # noqa
from pylab import mpl                       # noqa

plt.style.use("dark_background")
# Candle pen width, matching vnpy.chart.base.PEN_WIDTH used by CandleItem.
PEN_WIDTH_PX: float = 1.0
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']   # set font for Chinese
mpl.rcParams['axes.unicode_minus'] = False


# IV分解の積み上げ 2 段の色。前面になる段は重なりを透かすため半透明。
LEVEL_RGB: tuple = (0, 229, 138)      # 面の上下
SLIDE_RGB: tuple = (255, 170, 51)     # 滑り
# IV分解の合計（＝前日比IV）。限月の色は1限月目が純赤で、緑・橙に並べると
# 暗くて読めない。3行を同じだけ読ませたいので、分解中だけ白で出す。
TOTAL_RGB: tuple = (255, 255, 255)
DECOMP_FRONT_ALPHA: int = 130


class OptionDailyHistoryChart(QtWidgets.QWidget):
    """1銘柄の日次推移（建玉残高・建玉前日比・出来高）。

    IVカーブの中段パネルでバーを押すと開く。データは日足スナップショット
    （毎営業日15:45）をそのまま並べたもの。建玉残高はJPXが引け後に1日1回
    出す値なので、この粒度で十分。
    """

    CALL_COLOR: str = "#ffa500"
    PUT_COLOR: str = "#9b7bff"
    DAY_CHOICES: tuple = (10, 20, 30, 60, 90, 120, 250)

    def __init__(
        self,
        option_engine: OptionEngine,
        chain_symbol: str,
        strike: float,
        option_type: int,
    ) -> None:
        """option_type: 1=コール, -1=プット, 0=両方"""
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.chain_symbol: str = chain_symbol
        self.strike: float = strike
        self.option_type: int = option_type
        self.month: str = chain_symbol.split(".")[0]

        self.curves: dict = {}
        self.cursor_lines: dict = {}
        self.cursor_labels: dict = {}
        # カーソル用。reload のたびに引き直す。
        #   dates      … 表示している営業日（X=0,1,2… に対応）
        #   values[i]  … {段のキー: {系列名: 値}}
        self.dates: list = []
        self.values: list = []
        self.series_labels: list = []
        self.init_ui()
        self.reload()

    # ------------------------------------------------------------------ UI
    def init_ui(self) -> None:
        cp_text: str = {1: "コール", -1: "プット"}.get(self.option_type, "コール/プット")
        self.setWindowTitle(f"{self.month} {cp_text} {self.strike:.0f} 日次推移")
        self.resize(900, 700)

        self.days_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for days in self.DAY_CHOICES:
            self.days_combo.addItem(f"{days}日", days)
        self.days_combo.setCurrentIndex(2)
        self.days_combo.currentIndexChanged.connect(lambda *_: self.reload())

        reload_button: QtWidgets.QPushButton = QtWidgets.QPushButton("再読込")
        reload_button.clicked.connect(self.reload)

        self.status_label: QtWidgets.QLabel = QtWidgets.QLabel("")

        hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox.addWidget(QtWidgets.QLabel("期間"))
        hbox.addWidget(self.days_combo)
        hbox.addWidget(reload_button)
        hbox.addWidget(self.status_label)
        hbox.addStretch()

        window: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
        self.plots: dict = {}
        for row, (key, title) in enumerate(
            (("oi", "建玉残高"), ("oi_diff", "建玉前日比"), ("volume", "出来高"))
        ):
            plot = window.addPlot(row=row, col=0, title=title)
            plot.showGrid(x=True, y=True)
            plot.setLabel("left", title)
            plot.setMenuEnabled(False)
            plot.setMouseEnabled(False, False)
            if row:
                plot.setXLink(self.plots["oi"])
            if row == 1:
                # 前日比は0をまたぐので、どこが増減の境かを分かるようにする。
                plot.addLine(y=0, pen=pg.mkPen("#808080", width=1))
            self.plots[key] = plot

            # カーソル。3段とも同じ日に合わせ、各段にその日の値を出す。
            vline = pg.InfiniteLine(
                angle=90, movable=False,
                pen=pg.mkPen(color=(221, 221, 221, 140), width=1),
            )
            plot.addItem(vline, ignoreBounds=True)
            vline.hide()
            self.cursor_lines[key] = vline

            label = pg.TextItem(color="#dddddd", anchor=(0, 0))
            label.setFont(QtGui.QFont("", 10))
            label.setParentItem(plot.vb)
            label.setPos(8, 4)
            label.hide()
            self.cursor_labels[key] = label

        self.plots["oi"].addLegend(colCount=2)

        self.cursor_proxy = pg.SignalProxy(
            self.plots["oi"].scene().sigMouseMoved,
            rateLimit=60, slot=self._on_mouse_move,
        )

        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addWidget(window)
        self.setLayout(vbox)

    # ---------------------------------------------------------------- data
    def option_symbols(self) -> list:
        """この窓で出す (銘柄, 表示名, 色)。"""
        wanted: tuple = (1, -1) if self.option_type == 0 else (self.option_type,)
        result: list = []
        for option_type in wanted:
            cp_char: str = "C" if option_type > 0 else "P"
            label: str = "コール" if option_type > 0 else "プット"
            color: str = self.CALL_COLOR if option_type > 0 else self.PUT_COLOR
            result.append((
                f"{self.month}-{cp_char}-{self.strike:.0f}", label, color
            ))
        return result

    def session_dates(self) -> set:
        """日中立会があった日付（engine が先物1分足から作ったもの）。"""
        prev_day_data = getattr(self.option_engine, "prev_day_option", None)
        return set(getattr(prev_day_data, "trading_dates", None) or set())

    def load_bars(self, symbol: str, days: int) -> list:
        """日足スナップショットを古い順に。立会のなかった日付は外す。

        スナップショットの日付は書いた時点で想定した翌営業日なので、金曜
        夜間セッションぶんが土曜、連休前の夜間ぶんが祝日のラベルになる。
        そのまま並べると、同じ営業日が2回出てきて前日比がずれる。
        """
        end: datetime = datetime.now(DB_TZ)
        start: datetime = end - timedelta(days=days * 3 + 20)
        database: BaseDatabase = get_database()
        bars: list = database.load_bar_data(
            symbol=symbol,
            exchange=Exchange.JPX,
            interval=Interval.DAILY,
            start=start,
            end=end,
        )

        sessions: set = self.session_dates()
        # 祝日の判定は engine が見ている範囲でしかできない。それより古い
        # 日付は土日だけで判定する。
        oldest = min(sessions) if sessions else None

        kept: list = []
        for bar in bars:
            date = bar.datetime.date()
            if date.weekday() >= 5:
                continue
            if oldest is not None and date >= oldest and date not in sessions:
                continue
            kept.append(bar)
        return kept[-days:] if len(kept) > days else kept

    # -------------------------------------------------------------- cursor
    def _hide_cursor(self) -> None:
        for key in self.plots:
            self.cursor_lines[key].hide()
            self.cursor_labels[key].hide()

    def _on_mouse_move(self, event) -> None:
        """3段とも、マウスに一番近い営業日に縦線を合わせて値を出す。"""
        if not self.dates:
            return
        pos = event[0]
        inside = next(
            (p for p in self.plots.values() if p.sceneBoundingRect().contains(pos)),
            None,
        )
        if inside is None:
            self._hide_cursor()
            return

        # 日足なので、棒と棒の間でも値が消えないよう一番近い日に吸い付かせる。
        x: float = inside.vb.mapSceneToView(pos).x()
        index: int = min(max(int(round(x)), 0), len(self.dates) - 1)
        date_text: str = self.dates[index].strftime("%m/%d(%a)")
        row: dict = self.values[index]

        for key, plot in self.plots.items():
            self.cursor_lines[key].setPos(index)
            self.cursor_lines[key].show()

            parts: list = []
            for label in self.series_labels:
                value = row[key].get(label)
                if value is None:
                    parts.append(f"{label} -")
                elif key == "oi_diff":
                    parts.append(f"{label} {value:+,.0f}")
                else:
                    parts.append(f"{label} {value:,.0f}")
            text: str = "  ".join(parts)
            self.cursor_labels[key].setText(
                f"{date_text}  {text}" if key == "oi" else text
            )
            self.cursor_labels[key].show()

    def reload(self) -> None:
        """引き直して描く。"""
        days: int = self.days_combo.currentData() or 30
        series: list = []
        for symbol, label, color in self.option_symbols():
            bars = self.load_bars(symbol, days)
            if bars:
                series.append((symbol, label, color, bars))

        for key, plot in self.plots.items():
            plot.clear()
            # clear() はカーソルの縦線も消すので、入れ直す。
            plot.addItem(self.cursor_lines[key], ignoreBounds=True)
        self.plots["oi_diff"].addLine(y=0, pen=pg.mkPen("#808080", width=1))
        self._hide_cursor()

        self.dates = []
        self.values = []
        self.series_labels = []

        if not series:
            self.status_label.setText("日足スナップショットがありません")
            return

        # 日付の目盛りは、出ている銘柄の日付をまとめたもの。コールとプットで
        # 記録のある日が違う（行使価格ごとに記録の窓が動く）ので、まとめて
        # から改めて期間ぶんに切る。銘柄ごとに切ると、期間より長い軸になる。
        dates: list = sorted({bar.datetime.date() for _, _, _, bars in series for bar in bars})
        if len(dates) > days:
            dates = dates[-days:]
            oldest_date = dates[0]
            series = [
                (symbol, label, color, [b for b in bars if b.datetime.date() >= oldest_date])
                for symbol, label, color, bars in series
            ]
            series = [item for item in series if item[3]]
            if not series:
                self.status_label.setText("日足スナップショットがありません")
                return
        index_of: dict = {date: i for i, date in enumerate(dates)}
        ticks: list = [(i, date.strftime("%m/%d")) for i, date in enumerate(dates)]
        step: int = max(1, len(ticks) // 12)
        for plot in self.plots.values():
            plot.getAxis("bottom").setTicks([ticks[::step]])

        self.dates = dates
        self.series_labels = [label for _, label, _, _ in series]
        self.values = [
            {"oi": {}, "oi_diff": {}, "volume": {}} for _ in dates
        ]

        width: float = 0.8 / max(1, len(series))
        for offset, (symbol, label, color, bars) in enumerate(series):
            xs: list = [index_of[bar.datetime.date()] for bar in bars]
            oi: list = [bar.open_interest for bar in bars]
            volume: list = [bar.volume for bar in bars]
            # 建玉前日比は、1本前のスナップショットとの差。間が飛んでいる日と、
            # どちらかが0（記録が無い）の日は出さない。記録を取り始めた日に
            # 0からの差が立って、実際の増減が読めなくなるため。
            diff_x: list = []
            diff_y: list = []
            for i in range(1, len(bars)):
                if xs[i] - xs[i - 1] != 1:
                    continue
                if not oi[i] or not oi[i - 1]:
                    continue
                diff_x.append(xs[i])
                diff_y.append(oi[i] - oi[i - 1])

            for i, bar in enumerate(bars):
                row = self.values[xs[i]]
                row["oi"][label] = oi[i]
                row["volume"][label] = volume[i]
            for x, value in zip(diff_x, diff_y):
                self.values[x]["oi_diff"][label] = value

            pen = pg.mkPen(color=color, width=2)
            self.plots["oi"].plot(
                xs, oi, pen=pen, symbol="o", symbolSize=6,
                symbolBrush=color, name=f"{label} {self.strike:.0f}",
            )
            shift: float = (offset - (len(series) - 1) / 2.0) * width
            self.plots["oi_diff"].addItem(pg.BarGraphItem(
                x=[x + shift for x in diff_x], height=diff_y,
                width=width, brush=pg.mkBrush(color),
            ))
            self.plots["volume"].addItem(pg.BarGraphItem(
                x=[x + shift for x in xs], height=volume,
                width=width, brush=pg.mkBrush(color),
            ))

        last_bars = series[0][3]
        self.status_label.setText(
            f"{len(dates)}営業日  "
            f"{dates[0].strftime('%Y/%m/%d')} 〜 {dates[-1].strftime('%Y/%m/%d')}  "
            f"（最新 建玉 {last_bars[-1].open_interest:,.0f} / "
            f"出来高 {last_bars[-1].volume:,.0f}）"
        )


class OptionVolatilityChart(QtWidgets.QWidget):

    signal_timer: QtCore.Signal = QtCore.Signal(Event)

    # 中段パネルの表示内容。(表示名, キー)
    VOLUME_MODES: tuple = (
        ("出来高", "volume"),
        ("建玉残高", "oi"),
        ("建玉前週比", "oi_w1"),
        ("建玉前日比", "oi_d1"),
    )
    # 建玉パネルで数字を添えるバーの本数（コール・プットそれぞれの上位）
    OI_LABEL_COUNT: int = 10
    # パネルの見出しと縦軸の名前
    VOLUME_MODE_TITLES: dict = {
        "volume": "出来高",
        "oi": "建玉残高",
        "oi_d1": "建玉前日比",
        "oi_w1": "建玉前週比",
    }

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        """"""
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.event_engine: EventEngine = option_engine.event_engine
        self.portfolio_name: str = portfolio_name

        self.timer_count: int = 0
        self.timer_trigger: int = 3

        self.chain_checks: dict[str, QtWidgets.QCheckBox] = {}
        self.put_bid_curves: dict[str, pg.PlotCurveItem] = {}
        self.put_ask_curves: dict[str, pg.PlotCurveItem] = {}
        self.put_mid_curves: dict[str, pg.PlotCurveItem] = {}

        self.call_bid_curves: dict[str, pg.PlotCurveItem] = {}
        self.call_ask_curves: dict[str, pg.PlotCurveItem] = {}
        self.call_mid_curves: dict[str, pg.PlotCurveItem] = {}
        # self.pricing_curves: dict[str, pg.PlotCurveItem] = {}
        self.eris_p_strike_lines: dict[str, pg.InfiniteLine] = {}
        self.eris_c_strike_lines: dict[str, pg.InfiniteLine] = {}
        self.delta002_p_strike_lines: dict[str, pg.InfiniteLine] = {}
        self.delta002_c_strike_lines: dict[str, pg.InfiniteLine] = {}

        self.atm_strike_lines: dict[str, pg.InfiniteLine] = {}
        self.underlying_price_lines: dict[str, pg.InfiniteLine] = {}
        self.prev_underlying_price_lines: dict[str, pg.InfiniteLine] = {}
        self.prev_underlying_prices: dict[str, float] = {}
        self._prev_underlying_loaded_date: str | None = None
        self.total_volume_bars: dict[str, pg.BarGraphItem] = {}
        # 建玉残高（および前日比・前週比）。コールとプットは合算せず、
        # 行使価格の右と左に分けて並べる。
        self.oi_call_bars: dict[str, pg.BarGraphItem] = {}
        self.oi_put_bars: dict[str, pg.BarGraphItem] = {}
        # 中段パネルに今描いてあるバーの位置。クリックした場所から銘柄を
        # 引くのに使う。(x座標, 限月, 行使価格, 1=C/-1=P/0=両方)
        self._volume_bar_hits: list = []
        self._volume_bar_width: float = 100.0
        # 開いた日次推移の窓。参照を持っておかないと即座に閉じてしまう。
        self.history_windows: list = []

        self.prev_call_curves: dict[str, pg.PlotCurveItem] = {}
        self.prev_put_curves: dict[str, pg.PlotCurveItem] = {}
        # 前日IV + 面の上下 only: what today's curve would be if the futures had
        # not moved at all. Above the 前日 curve = vol was bought this session,
        # below it = sold — with the strike-sliding effect taken out.
        self.level_curves: dict[str, pg.PlotCurveItem] = {}

        self.iv_diff_pos_bars: dict[str, pg.BarGraphItem] = {}
        self.iv_diff_neg_bars: dict[str, pg.BarGraphItem] = {}
        # IV分解: the same 前日比IV split into 面の上下 (the surface moving at
        # constant moneyness) and 滑り (the fixed strike sliding along today's
        # curve because the futures moved). The two always sum to 前日比IV.
        self.iv_level_bars: dict[str, pg.BarGraphItem] = {}
        self.iv_slide_bars: dict[str, pg.BarGraphItem] = {}
        # Δ値 / IV / 価格 / 売買差 for the strike above and below each Δ0.1
        # strike — the next candidates when the Δ0.1 one is not tradable.
        self.eris_neighbor_labels: dict[str, list[pg.TextItem]] = {}
        # Δ0.1 / Δ0.15P/0.08C の線のラベルと、作ったときの高さ（0〜1）。
        # 重なりを避けて持ち上げるとき、毎回ここから計算し直す
        # （前回ずらした位置からさらにずらすと、際限なく上がっていく）。
        self.strike_label_anchors: list[tuple[str, object, float]] = []
        # 持ち上げた数字と、その行使価格の点をつなぐ引き出し線。
        # 並べ直すたびに引き直すので、消せるように持っておく。
        self._label_leaders: list = []
        self.iv_diff_pos_text_items: dict[str, list[pg.TextItem]] = {} # Added for IV diff text
        self.iv_diff_neg_text_items: dict[str, list[pg.TextItem]] = {} # Added for IV diff text
        self.total_volume_text_items: dict[str, list[pg.TextItem]] = {} # Added for Volume text
        self.chain_colors: dict[str, tuple] = {} # Added to store color for each chain
        # (plot, item, label) per chain, so the legends can be rebuilt with
        # only the checked 限月 in them.
        self._legend_entries: dict[str, list[tuple]] = {}

        self.underlying_line_positions: list[float] = [0.4, 0.3, 0.6, 0.2, 0.7, 0.1, 0.8, 0.9, 0.15]

        self.colors: list = [
            (255, 0, 0),
            (255, 255, 0),
            (0, 255, 0),
            (0, 0, 255),
            (0, 128, 0),
            (19, 234, 201),
            (195, 46, 212),
            (250, 194, 5),
            (0, 114, 189),
        ]

        self.init_ui()
        self.register_event()

    def init_ui(self) -> None:
        """"""
        self.setWindowTitle("インプライド・ボラティリティ・カーブ（IV）")

        # Create checkbox for each chain
        hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        chain_symbols: list = list(portfolio.chains.keys())
        chain_symbols.sort()

        hbox.addStretch()

        for chain_symbol in chain_symbols:
            chain_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox()
            chain_check.setText(chain_symbol.split(".")[0])
            chain_check.setChecked(True)
            chain_check.stateChanged.connect(self.update_curve_visible)

            hbox.addWidget(chain_check)
            self.chain_checks[chain_symbol] = chain_check

        hbox.addStretch()

        # Split 前日比IV into its two causes (see iv_level_bars).
        self.decomp_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("IV分解")
        self.decomp_check.setToolTip(
            "前日比IVを「面の上下」と「滑り」に分解して積み上げ表示します。\n"
            "面の上下 = 同じモネネス K/F で測ったIVの変化（ボラ水準そのものの動き）\n"
            "滑り     = 先物が動いて K/F がカーブ上を移動した分\n"
            "2つの合計は前日比IVに一致します。"
        )
        self.decomp_check.toggled.connect(self._on_decomp_toggled)
        hbox.addWidget(self.decomp_check)

        # 中段パネルに何を出すか。出来高と建玉残高は同じ場所を使い回す。
        self.volume_mode_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for label, key in self.VOLUME_MODES:
            self.volume_mode_combo.addItem(label, key)
        self.volume_mode_combo.setToolTip(
            "中段のパネルに出すものを選びます。\n"
            "  出来高       本日の約定枚数（コール＋プットの合計）\n"
            "  建玉残高     銘柄ごとの建玉残高（コール／プット別）\n"
            "  建玉前週比   当該週の初日からの増減\n"
            "  建玉前日比   前営業日の引けからの増減\n"
            "建玉残高はJPXが引け後に1日1回出す値なので、前日比・前週比は"
            "日足スナップショットに記録したぶんから計算します。"
        )
        self.volume_mode_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.volume_mode_combo.currentIndexChanged.connect(self._on_volume_mode_changed)
        hbox.addWidget(self.volume_mode_combo)

        # Re-read the previous session's option data (e.g. after editing bars
        # in the database) without restarting the app.
        self.reload_prev_button: QtWidgets.QPushButton = QtWidgets.QPushButton(
            "前日データ再読込"
        )
        self.reload_prev_button.setToolTip(
            "前日オプションデータをDBから再読込します。\n"
            "IVカーブの前日線・IV差分と、株価チャートのIV時系列に反映されます。"
        )
        self.reload_prev_button.clicked.connect(self.reload_prev_day_data)
        hbox.addWidget(self.reload_prev_button)

        self.reload_prev_label: QtWidgets.QLabel = QtWidgets.QLabel("")
        hbox.addWidget(self.reload_prev_label)

        # Create graphics window
        pg.setConfigOptions(antialias=True)

        graphics_window: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
        self.impv_chart = graphics_window.addPlot(row=0, col=0, title="インプライド・ボラティリティ・カーブ")
        self.impv_chart.showGrid(x=True, y=True)
        self.impv_chart.setLabel("left", "インプライド・ボラティリティ")
        # X軸の名前（権利行使価格）は出さず、その行に先物σの値段の札を置く。
        # 名前を消すと軸が目盛りの1行ぶんに縮むので、高さを固定して行を残す。
        self.impv_chart.getAxis("bottom").setHeight(44)
        self.impv_chart.addLegend()
        self.impv_chart.setMenuEnabled(False)
        self.impv_chart.setMouseEnabled(False, False)

        # Crosshair cursor for impv_chart
        self.impv_vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("gray", width=0.8, style=QtCore.Qt.DashLine))
        self.impv_hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("gray", width=0.8, style=QtCore.Qt.DashLine))
        self.impv_chart.addItem(self.impv_vline, ignoreBounds=True)
        self.impv_chart.addItem(self.impv_hline, ignoreBounds=True)
        self.impv_vline.hide()
        self.impv_hline.hide()

        self.impv_cursor_label = pg.TextItem(color="white", anchor=(0, 1))
        self.impv_cursor_label.setFont(QtGui.QFont("", 11))
        self.impv_chart.addItem(self.impv_cursor_label, ignoreBounds=True)
        self.impv_cursor_label.hide()

        self.impv_proxy = pg.SignalProxy(
            self.impv_chart.scene().sigMouseMoved, rateLimit=60, slot=self._on_impv_mouse_move
        )

        # 先物のσ縦線（ペイオフ図の損益チャートと同じ）。前日先物 ×
        # (1 ± ATM日率IV × n)、n = 0.5 / 1.0 / 1.5 / 2.0。上は赤・下は水色の
        # 破線。各線（と 0σ = 前日先物）の値段を下のX軸の上に札で出す。
        # 札は PlotItem の子にして、描画範囲の外（X軸の目盛りの列）に置く。
        impv_plot_item = self.impv_chart
        self.fut_sigma_lines: list[tuple[float, pg.InfiniteLine | None, pg.TextItem]] = []
        for mult in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0):
            if mult > 0:
                rgb: tuple = (255, 75, 75)
            elif mult < 0:
                rgb = (75, 255, 255)
            else:
                rgb = (255, 165, 0)     # 前日先物の線と同じ橙
            line: pg.InfiniteLine | None = None
            if mult:
                line = pg.InfiniteLine(
                    angle=90, movable=False,
                    pen=pg.mkPen(color=rgb + (110,), width=1.5,
                                 style=QtCore.Qt.PenStyle.DashLine),
                )
                line.hide()
                self.impv_chart.addItem(line, ignoreBounds=True)
            tag = pg.TextItem(color=rgb, anchor=(0.5, 1.0),
                              fill=pg.mkBrush((16, 20, 24)))
            tag.setFont(QtGui.QFont("Arial", 8))
            tag.setParentItem(impv_plot_item)
            tag.setZValue(20)
            tag.hide()
            self.fut_sigma_lines.append((mult, line, tag))
        self._fut_sigma_prices: dict[float, float] = {}
        impv_vb = self.impv_chart.getViewBox()
        impv_vb.sigRangeChanged.connect(self._place_fut_sigma_tags)
        impv_vb.sigResized.connect(self._place_fut_sigma_tags)

        graphics_window.nextRow()

        self.volume_chart = graphics_window.addPlot(row=1, col=0, title="出来高")
        self.volume_chart.showGrid(x=True, y=True)
        self.volume_chart.setLabel("left", "出来高")
        self.volume_chart.setLabel("bottom", "権利行使価格")
        self.volume_chart.setXLink(self.impv_chart)
        volume_legend = self.volume_chart.addLegend(colCount=2)
        volume_legend.anchor((0, 1), (0, 1)) # Anchor top-left of legend to top-left of plot
        volume_legend.setOffset((1, 1)) # Add padding (10 right, 10 down)
        self.volume_chart.setMenuEnabled(False)
        self.volume_chart.setMouseEnabled(False, False)
        self.volume_chart.setMaximumHeight(200)
        # バーを押したら、その銘柄の日次推移を別窓で出す。
        self.volume_chart.scene().sigMouseClicked.connect(self._on_volume_chart_clicked)

        graphics_window.nextRow()

        self.iv_diff_chart = graphics_window.addPlot(row=2, col=0, title="前日比IV")
        self.iv_diff_chart.showGrid(x=True, y=True)
        self.iv_diff_chart.setLabel("left", "IV前日比")
        self.iv_diff_chart.setLabel("bottom", "権利行使価格")
        self.iv_diff_chart.setXLink(self.impv_chart)
        # Legend on the title row rather than inside the plot: parented to the
        # PlotItem (not its ViewBox) so it can sit in the band above the axes,
        # and laid out in one wide row.
        iv_diff_legend = self.iv_diff_chart.addLegend(colCount=8, horSpacing=14)
        iv_diff_legend.setParentItem(self.iv_diff_chart)
        iv_diff_legend.anchor((0, 0), (0, 0), offset=(70, 0))
        self.iv_diff_chart.setMenuEnabled(False)
        self.iv_diff_chart.setMouseEnabled(False, False)
        self.iv_diff_chart.setMaximumHeight(400)

        # IVのσ帯（エントリー判定の前日比IVと同じ）。1σ = ATM IV / √252
        # （1日ぶんの想定変動、IVポイント）。±0.5σ, ±1.0σ … の水平線を
        # 白い破線で引き、左端に段の名前を出す。高さは update で入れる。
        sigma_pen = pg.mkPen(color=(255, 255, 255, 190), width=1,
                             style=QtCore.Qt.PenStyle.DashLine)
        # 段の名前と値は線とは別の TextItem にして、左のY軸のすぐ右に
        # 置く（InfiniteLine の label は位置が軸から離れてしまうため）。
        self.iv_sigma_lines: list[tuple[float, pg.InfiniteLine, pg.TextItem]] = []
        # 名前の字は左のY軸の目盛り数字と同じ（フォント・大きさ・色）。
        # 目盛りのフォントを指定していなければ、軸はアプリの既定フォントで描く。
        left_axis = self.iv_diff_chart.getAxis("left")
        tick_font = left_axis.style.get("tickFont") or QtWidgets.QApplication.font()
        tick_color = left_axis.textPen().color()
        for mult in SIGMA_STEPS:
            for sign in (1.0, -1.0):
                line = pg.InfiniteLine(angle=0, movable=False, pen=sigma_pen)
                line.setZValue(3)
                line.hide()
                self.iv_diff_chart.addItem(line, ignoreBounds=True)
                label = pg.TextItem(color=tick_color, anchor=(0.0, 0.5))
                label.setFont(QtGui.QFont(tick_font))
                label.setZValue(4)
                label.hide()
                self.iv_diff_chart.addItem(label, ignoreBounds=True)
                self.iv_sigma_lines.append((sign * mult, line, label))
        # 横の表示範囲が変わったら（窓の大きさ・IVカーブ側の範囲）、
        # 名前を左端に付け直す。
        iv_diff_vb = self.iv_diff_chart.getViewBox()
        iv_diff_vb.sigRangeChanged.connect(self._place_iv_sigma_labels)
        iv_diff_vb.sigResized.connect(self._place_iv_sigma_labels)

        for chain_symbol in chain_symbols:
            self.add_impv_curve(chain_symbol)

        # Set Layout
        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addWidget(graphics_window)
        self.setLayout(vbox)

    def register_event(self) -> None:
        """"""
        self.signal_timer.connect(self.process_timer_event)

        self.event_engine.register(EVENT_TIMER, self.signal_timer.emit)

    def process_timer_event(self, event: Event) -> None:
        """"""
        self.timer_count += 1
        if self.timer_count < self.timer_trigger:
            return
        self.timer_trigger = 0

        self.update_curve_data()
        self.update_curve_visible() # Ensure visibility is updated for newly created items

    def volume_mode(self) -> str:
        """中段パネルに何を出すか（"volume" / "oi" / "oi_d1" / "oi_w1"）。"""
        return self.volume_mode_combo.currentData() or "volume"

    def _on_volume_mode_changed(self, *_args) -> None:
        """中段パネルの表示内容を切り替える。"""
        title: str = self.VOLUME_MODE_TITLES.get(self.volume_mode(), "出来高")
        self.volume_chart.setTitle(title)
        self.volume_chart.setLabel("left", title)
        self.update_curve_data()
        self.update_curve_visible()

    def _open_interest_series(
        self, chain: "ChainData", mode: str
    ) -> tuple[dict[float, float], dict[float, float]]:
        """行使価格 → 建玉残高（または前日比・前週比）を、コール／プットで返す。

        残高そのものは今のティックから、比較対象は日足スナップショット
        （15:45）から取る。建玉残高はJPXが引け後に1日1回出す値なので、
        日足の粒度で足りる。

        比較対象の記録が無い銘柄は辞書に入れない。0 として描くと「増減なし」
        と区別がつかなくなるため。
        """
        call_now: dict[float, float] = {}
        put_now: dict[float, float] = {}
        for call in chain.calls.values():
            if call.tick and call.tick.open_interest:
                call_now[call.strike_price] = call.tick.open_interest
        for put in chain.puts.values():
            if put.tick and put.tick.open_interest:
                put_now[put.strike_price] = put.tick.open_interest

        if mode == "oi":
            return call_now, put_now

        prev_day_data = self.option_engine.prev_day_option
        if not prev_day_data:
            return {}, {}

        now: datetime = datetime.now(DB_TZ)
        if mode == "oi_d1":
            base_dt = prev_day_data.get_prev_day_datetime(now)
        else:
            base_dt = prev_day_data.get_week_start_datetime(now)
        call_base, put_base = prev_day_data.get_open_interest_curve(base_dt, chain)

        call_diff: dict[float, float] = {
            k: v - call_base[k] for k, v in call_now.items() if k in call_base
        }
        put_diff: dict[float, float] = {
            k: v - put_base[k] for k, v in put_now.items() if k in put_base
        }
        return call_diff, put_diff

    def _on_volume_chart_clicked(self, event) -> None:
        """中段パネルのバーを押したら、その銘柄の日次推移を別窓で出す。

        シーンはIVカーブと共用なので、中段パネルの中かどうかを先に見る。
        バーは行使価格の左右にずらして描いてあるので、押された位置に一番
        近いバーを探せば、コールかプットかまで決まる。
        """
        if not self._volume_bar_hits:
            return
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        scene_pos = event.scenePos()
        if not self.volume_chart.sceneBoundingRect().contains(scene_pos):
            return

        # 当たり判定は全限月ぶん貯めてあるが、チェックを外した限月のバーは
        # 描かれていない。同じ行使価格のバーは限月どうしで重なるので、ここで
        # 絞らないと、隠れているほうが先に見つかって別の限月の窓が開く。
        # （チェックの切替は再描画を呼ばないので、貯める側では絞れない。）
        hits: list = [
            hit for hit in self._volume_bar_hits if self._chain_shown(hit[1])
        ]
        if not hits:
            return

        point = self.volume_chart.vb.mapSceneToView(scene_pos)
        x: float = point.x()
        nearest: tuple = min(hits, key=lambda hit: abs(hit[0] - x))
        # 近くに何も無いところを押したときは開かない。
        if abs(nearest[0] - x) > max(self._volume_bar_width, 1.0):
            return

        # 同じ場所に複数の限月が重なっているときは、見た目で選べないので訊く。
        overlapped: list = [
            hit for hit in hits if abs(hit[0] - nearest[0]) < 1e-6
        ]
        if len(overlapped) > 1:
            chosen = self._ask_which_chain(overlapped)
            if chosen is None:
                return
        else:
            chosen = nearest

        bar_x, chain_symbol, strike, option_type = chosen

        window: OptionDailyHistoryChart = OptionDailyHistoryChart(
            self.option_engine, chain_symbol, strike, option_type
        )
        window.show()
        self.history_windows.append(window)
        # 閉じた窓はためない。
        self.history_windows = [w for w in self.history_windows if w.isVisible()]

    def _layout_impv_labels(self) -> None:
        """IVカーブの数字が重ならないように、上へ逃がす。

        コール側はカーブが寝ているので、Δ0.1 / Δ0.15P/0.08C の線のラベルも、隣の
        行使価格に付けた数字も、2限月ぶんが同じ高さに並ぶ。ラベルの横幅は
        行使価格にして4本ぶんほどあるため、そのままだと必ず重なる。

        置く順番:
          1. カーブ上の数字（隣の行使価格）… 高さが値そのものを指している
             ので、ここを動かさずに済ませたい。先に場所を取る。
          2. 線のラベル … 縦の位置に意味が無いので、重なるぶんは上へ逃がす。

        どちらも「相手の上端のすぐ上」へ飛ばすだけなので、段数は重なった
        数しか増えない。
        """
        if not self.isVisible():
            return
        view_box = self.impv_chart.vb
        (_x_min, _x_max), (y_min, y_max) = view_box.viewRange()
        span_y: float = y_max - y_min
        if span_y <= 0:
            return

        def view_rect(item) -> tuple | None:
            """画面上の占める範囲を、データ座標の (左, 右, 下, 上) で返す。"""
            scene_rect = item.sceneBoundingRect()
            if scene_rect.isEmpty():
                return None
            top_left = view_box.mapSceneToView(scene_rect.topLeft())
            bottom_right = view_box.mapSceneToView(scene_rect.bottomRight())
            left, right = sorted((top_left.x(), bottom_right.x()))
            bottom, top = sorted((top_left.y(), bottom_right.y()))
            return left, right, bottom, top

        def overlaps(a: tuple, b: tuple) -> bool:
            return not (
                a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
            )

        for leader in self._label_leaders:
            self.impv_chart.removeItem(leader)
        self._label_leaders.clear()

        placed: list[tuple] = []
        gap: float = span_y * 0.004        # ラベル同士のすき間
        # これ以上離れたら引き出し線を出す（数字1行ぶんくらい）
        leader_threshold: float = span_y * 0.02

        def lift(rect: tuple) -> float:
            """重ならなくなるまで持ち上げる量。上に出すぎるなら諦めて0。"""
            dy: float = 0.0
            for _ in range(len(placed) + 1):
                candidate = (rect[0], rect[1], rect[2] + dy, rect[3] + dy)
                blocker = next(
                    (other for other in placed if overlaps(candidate, other)), None
                )
                if blocker is None:
                    return dy
                dy = blocker[3] + gap - rect[2]
                if rect[3] + dy > y_max:
                    # 表示の外に追い出すくらいなら、重なっていても元の位置。
                    return 0.0
            return dy

        # ---- 1. カーブ上の数字。重なるときだけ上へ重ねる。
        neighbors: list = []
        for chain_symbol, items in self.eris_neighbor_labels.items():
            if not self._chain_shown(chain_symbol):
                continue
            neighbors.extend(items)
        neighbors.sort(key=lambda item: item.pos().x())
        for item in neighbors:
            item.setPos(*item.base_data_pos)

        for item in neighbors:
            rect = view_rect(item)
            if rect is None:
                continue
            dy: float = lift(rect)
            if dy:
                point_x: float = item.pos().x()
                point_y: float = item.pos().y()
                item.setPos(point_x, point_y + dy)
                if dy > leader_threshold:
                    self._add_label_leader(item, point_x, point_y, point_y + dy)
            placed.append((rect[0], rect[1], rect[2] + dy, rect[3] + dy))

        # ---- 2. 線のラベル。毎回いちど基準の高さに戻してから測る。
        line_labels: list = []
        for chain_symbol, line, base_position in self.strike_label_anchors:
            if not self._chain_shown(chain_symbol) or not line.isVisible():
                continue
            line.label.setPosition(base_position)
            line_labels.append((line.value(), line))
        line_labels.sort(key=lambda entry: entry[0])

        for _strike, line in line_labels:
            rect = view_rect(line.label)
            if rect is None:
                continue
            dy = lift(rect)
            if dy:
                line.label.setPosition(line.label.orthoPos + dy / span_y)
            placed.append((rect[0], rect[1], rect[2] + dy, rect[3] + dy))

    def _add_label_leader(
        self, item: pg.TextItem, x: float, y_point: float, y_label: float
    ) -> None:
        """数字と、その行使価格の点を細い線でつなぐ。

        数字の色をそのまま薄くして使う。点のすぐ上から始めて数字の下端
        までなので、カーブにも文字にもかからない。
        """
        color = item.color if hasattr(item, "color") else None
        rgb: tuple = tuple(pg.colorTuple(pg.mkColor(color))[:3]) if color else (200, 200, 200)
        leader = pg.PlotCurveItem(
            x=[x, x],
            y=[y_point, y_label],
            pen=pg.mkPen(color=rgb + (110,), width=1, style=QtCore.Qt.DotLine),
        )
        leader.setZValue(4)         # 数字(5)より後ろ、カーブより前
        # ignoreBounds: 縦軸の自動調整には数えさせない。逃がした数字まで
        # 届く線なので、数えると軸が伸び、それでまた数字が動いてしまう。
        self.impv_chart.addItem(leader, ignoreBounds=True)
        self._label_leaders.append(leader)

    # 前日比IVから外す遠いOTMのしきい値（両方を満たすものを外す）
    IV_DIFF_MIN_DELTA: float = 0.005
    IV_DIFF_MIN_PRICE: float = 10.0

    def _iv_diff_excluded(self, opt: OptionData) -> bool:
        """前日比IVの棒に入れないオプションか。|Δ| < 0.005 かつ 値段 < 10円。

        値段は気配の仲値（売り・買いが揃っていなければ直近の約定値）。
        値段が分からないものは判断できないので外さない。
        """
        if not opt.size:
            return False
        delta: float = abs(opt.theo_delta / opt.size)
        if delta >= self.IV_DIFF_MIN_DELTA:
            return False
        tick = opt.tick
        if tick is None:
            return False
        if tick.bid_price_1 and tick.ask_price_1:
            price: float = (tick.bid_price_1 + tick.ask_price_1) / 2
        else:
            price = tick.last_price or 0.0
        return 0 < price < self.IV_DIFF_MIN_PRICE

    def _chain_shown(self, chain_symbol: str) -> bool:
        """その限月をいま描いているか（チェックボックスの状態）。"""
        checkbox = self.chain_checks.get(chain_symbol)
        return checkbox is None or checkbox.isChecked()

    def _ask_which_chain(self, hits: list) -> tuple:
        """重なったバーのうち、どの限月かを選んでもらう。"""
        menu: QtWidgets.QMenu = QtWidgets.QMenu(self)
        actions: dict = {}
        for hit in sorted(hits, key=lambda hit: hit[1]):
            _bar_x, chain_symbol, strike, option_type = hit
            name: str = chain_symbol.split(".")[0]
            kind: str = {1: "コール", -1: "プット"}.get(option_type, "")
            action = menu.addAction(f"{name}　{strike:.0f}　{kind}".rstrip("　"))
            action.setData(chain_symbol)
            actions[action] = hit
        return actions.get(menu.exec(QtGui.QCursor.pos()))

    def _on_decomp_toggled(self, checked: bool) -> None:
        """Switch the bottom subplot between 前日比IV and its decomposition."""
        self.iv_diff_chart.setTitle(
            "前日比IV　＝　面の上下（緑）＋ 滑り（橙）" if checked else "前日比IV"
        )
        self.update_curve_data()
        self.update_curve_visible()

    def reload_prev_day_data(self) -> None:
        """Reload the previous session's option data and redraw right away.

        The engine also pushes EVENT_OPTION_PREV_DAY_DATA, which is what makes
        株価チャート's IV series (it caches 今日IV−前日IV per bar) pick the new
        values up."""
        count: int = self.option_engine.reload_prev_day_option_data()
        self.update_curve_data()
        self.update_curve_visible()
        self.reload_prev_label.setText(
            f"再読込 {datetime.now().strftime('%H:%M:%S')} ({count}件)"
        )

    def add_impv_curve(self, chain_symbol: str) -> None:
        """"""
        symbol_size: int = 14
        symbol: str = chain_symbol.split(".")[0]
        color: tuple = self.colors.pop(0)
        self.chain_colors[chain_symbol] = color # Store the color for this chain
        pen: QtGui.QPen = pg.mkPen(color, width=2)
        pen_dot: QtGui.QPen = pg.mkPen(color, style=QtCore.Qt.DotLine)
        pen_prev_day: QtGui.QPen = pg.mkPen(color, style=QtCore.Qt.DashLine)

        self.call_mid_curves[chain_symbol] = self.impv_chart.plot(
            symbolSize=0,
            name=symbol + " コール",
            pen=pen,
        )
        self.put_mid_curves[chain_symbol] = self.impv_chart.plot(
            symbolSize=0,
            name=symbol + " プット",
            pen=pen,
        )

        self.call_bid_curves[chain_symbol] = self.impv_chart.plot(
            pen=None,
            symbolSize=symbol_size,
            symbol="t1",
            name=symbol + " コール買",
            symbolBrush=color
        )
        self.call_ask_curves[chain_symbol] = self.impv_chart.plot(
            pen=None,
            symbolSize=symbol_size,
            symbol="t1",
            name=symbol + " コール売",
            symbolBrush=color
        )
        self.put_bid_curves[chain_symbol] = self.impv_chart.plot(
            pen=None,
            symbolSize=symbol_size,
            symbol="t",
            name=symbol + " プット買",
            symbolBrush=color
        )
        self.put_ask_curves[chain_symbol] = self.impv_chart.plot(
            pen=None,
            symbolSize=symbol_size,
            symbol="t",
            name=symbol + " プット売",
            symbolBrush=color
        )

        # self.pricing_curves[chain_symbol] = self.impv_chart.plot(
        #     symbolSize=symbol_size,
        #     symbol="o",
        #     name=symbol + " 定价",
        #     pen=pen_dot,
        #     symbolBrush=color
        # )

        self.prev_call_curves[chain_symbol] = self.impv_chart.plot(
            symbolSize=0,
            name=symbol + " 前日コール",
            pen=pen_prev_day,
        )
        self.prev_put_curves[chain_symbol] = self.impv_chart.plot(
            symbolSize=0,
            name=symbol + " 前日プット",
            pen=pen_prev_day,
        )

        self.level_curves[chain_symbol] = self.impv_chart.plot(
            symbolSize=0,
            name=symbol + " 前日IV+面の上下",
            pen=pg.mkPen(color=(0, 229, 138), width=2, style=QtCore.Qt.DashDotLine),
        )

        p_line_pen = pg.mkPen(color=color, width=2, style=QtCore.Qt.DotLine)
        c_line_pen = pg.mkPen(color=color, width=2, style=QtCore.Qt.DotLine)
        atm_line_pen = pg.mkPen(color=(255, 174, 201), width=2, style=QtCore.Qt.DotLine)
        underlying_line_pen = pg.mkPen(color=(0, 255, 255), width=2, style=QtCore.Qt.DotLine)
        prev_underlying_line_pen = pg.mkPen(color=(255, 165, 0), width=2, style=QtCore.Qt.DashLine)
        position = self.underlying_line_positions.pop(0)
        prev_position = max(0.05, position - 0.08)

        # Stagger label positions per chain so month1/month2 strike-line labels
        # don't overlay each other when the lines sit at similar strikes.
        chain_index = len(self.eris_p_strike_lines)
        label_shift = chain_index * 0.08
        # コールのラベルもプットと同じく上側に置く（同じ高さの段）。

        self.eris_p_strike_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=p_line_pen,
            label="プットΔ0.1",
            labelOpts={'position': max(0.05, 0.95 - label_shift), 'color': color, 'fill': (200,200,200,50), 'movable': False}
        )
        self.eris_c_strike_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=c_line_pen,
            label="コールΔ0.1",
            labelOpts={'position': max(0.05, 0.95 - label_shift), 'color': color, 'fill': (200,200,200,50), 'movable': False}
        )

        self.delta002_p_strike_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=p_line_pen,
            label="プットΔ0.15",
            labelOpts={'position': max(0.05, 0.92 - label_shift), 'color': color, 'fill': (200,200,200,50), 'movable': False}
        )
        self.delta002_c_strike_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=c_line_pen,
            label="コールΔ0.08",
            labelOpts={'position': max(0.05, 0.92 - label_shift), 'color': color, 'fill': (200,200,200,50), 'movable': False}
        )


        self.atm_strike_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=atm_line_pen,
            label=symbol + " ATM",
            labelOpts={'position': 0.5, 'color': (255, 174, 201), 'fill': (200,200,200,50), 'movable': False}
        )
        self.underlying_price_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=underlying_line_pen,
            label=symbol + " 先物",
            labelOpts={'position': position, 'color': (0, 255, 255), 'fill': (200, 200, 200, 50), 'movable': False}
        )
        self.prev_underlying_price_lines[chain_symbol] = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=prev_underlying_line_pen,
            label=symbol + " 前日先物",
            labelOpts={'position': prev_position, 'color': (255, 165, 0), 'fill': (200, 200, 200, 50), 'movable': False}
        )

        for line, base_position in (
            (self.eris_p_strike_lines[chain_symbol], max(0.05, 0.95 - label_shift)),
            (self.eris_c_strike_lines[chain_symbol], max(0.05, 0.95 - label_shift)),
            (self.delta002_p_strike_lines[chain_symbol], max(0.05, 0.92 - label_shift)),
            (self.delta002_c_strike_lines[chain_symbol], max(0.05, 0.92 - label_shift)),
        ):
            self.strike_label_anchors.append((chain_symbol, line, base_position))

        self.impv_chart.addItem(self.eris_p_strike_lines[chain_symbol])
        self.impv_chart.addItem(self.eris_c_strike_lines[chain_symbol])
        self.impv_chart.addItem(self.delta002_p_strike_lines[chain_symbol])
        self.impv_chart.addItem(self.delta002_c_strike_lines[chain_symbol])
        self.impv_chart.addItem(self.atm_strike_lines[chain_symbol])
        self.impv_chart.addItem(self.underlying_price_lines[chain_symbol])
        self.impv_chart.addItem(self.prev_underlying_price_lines[chain_symbol])

        self.eris_p_strike_lines[chain_symbol].hide()
        self.eris_c_strike_lines[chain_symbol].hide()
        self.delta002_p_strike_lines[chain_symbol].hide()
        self.delta002_c_strike_lines[chain_symbol].hide()
        self.atm_strike_lines[chain_symbol].hide()
        self.underlying_price_lines[chain_symbol].hide()
        self.prev_underlying_price_lines[chain_symbol].hide()

        self.total_volume_bars[chain_symbol] = pg.BarGraphItem(
            x=[],
            height=[],
            width=1.0,
            brush=pg.mkBrush(color=color), # Use a neutral color for combined volume
            name=symbol
        )
        self.volume_chart.addItem(self.total_volume_bars[chain_symbol])

        # 建玉残高はコール／プットを分けて出す。限月の色をそのまま使い、
        # プットは薄くして区別する（前日比IVの正負バーと同じ描き分け）。
        self.oi_call_bars[chain_symbol] = pg.BarGraphItem(
            x=[], height=[], width=1.0,
            brush=pg.mkBrush(color=color),
            name=f"{symbol} コール建玉",
        )
        self.oi_put_bars[chain_symbol] = pg.BarGraphItem(
            x=[], height=[], width=1.0,
            brush=pg.mkBrush(color=color + (100,)),
            name=f"{symbol} プット建玉",
        )
        self.volume_chart.addItem(self.oi_call_bars[chain_symbol])
        self.volume_chart.addItem(self.oi_put_bars[chain_symbol])
        self.oi_call_bars[chain_symbol].hide()
        self.oi_put_bars[chain_symbol].hide()

        self.iv_diff_pos_bars[chain_symbol] = pg.BarGraphItem(
            x=[],
            height=[],
            width=1.0,
            brush=pg.mkBrush(color=color),
            name=symbol
        )
        self.iv_diff_neg_bars[chain_symbol] = pg.BarGraphItem(
            x=[],
            height=[],
            width=1.0,
            brush=pg.mkBrush(color=color + (100,)),
            name=symbol
        )
        self.iv_diff_chart.addItem(self.iv_diff_pos_bars[chain_symbol])
        self.iv_diff_chart.addItem(self.iv_diff_neg_bars[chain_symbol])

        # IV分解の積み上げ2本（既定では非表示）
        self.iv_level_bars[chain_symbol] = pg.BarGraphItem(
            x=[], height=[], y0=[], width=1.0,
            brush=pg.mkBrush(color=LEVEL_RGB),
            pen=pg.mkPen(color=LEVEL_RGB),
            name=f"{symbol} 面の上下",
        )
        self.iv_slide_bars[chain_symbol] = pg.BarGraphItem(
            x=[], height=[], y0=[], width=1.0,
            brush=pg.mkBrush(color=SLIDE_RGB),
            pen=pg.mkPen(color=SLIDE_RGB),
            name=f"{symbol} 滑り",
        )
        self.iv_diff_chart.addItem(self.iv_level_bars[chain_symbol])
        self.iv_diff_chart.addItem(self.iv_slide_bars[chain_symbol])
        self.iv_level_bars[chain_symbol].hide()
        self.iv_slide_bars[chain_symbol].hide()

        self.eris_neighbor_labels[chain_symbol] = []
        self.iv_diff_pos_text_items[chain_symbol] = [] # Initialize list for text items
        self.iv_diff_neg_text_items[chain_symbol] = []
        self.total_volume_text_items[chain_symbol] = []

        # Register every named item so the legends can be rebuilt with only
        # the checked 限月 (see _rebuild_legends).
        self._legend_entries[chain_symbol] = []
        for item, label in (
            (self.call_mid_curves[chain_symbol], symbol + " コール"),
            (self.put_mid_curves[chain_symbol], symbol + " プット"),
            (self.call_bid_curves[chain_symbol], symbol + " コール買"),
            (self.call_ask_curves[chain_symbol], symbol + " コール売"),
            (self.put_bid_curves[chain_symbol], symbol + " プット買"),
            (self.put_ask_curves[chain_symbol], symbol + " プット売"),
            (self.prev_call_curves[chain_symbol], symbol + " 前日コール"),
            (self.prev_put_curves[chain_symbol], symbol + " 前日プット"),
            (self.level_curves[chain_symbol], symbol + " 前日IV+面の上下"),
        ):
            self._register_legend(chain_symbol, self.impv_chart, item, label)
        self._register_legend(
            chain_symbol, self.volume_chart,
            self.total_volume_bars[chain_symbol], symbol,
        )
        self._register_legend(
            chain_symbol, self.volume_chart,
            self.oi_call_bars[chain_symbol], f"{symbol} コール建玉",
        )
        self._register_legend(
            chain_symbol, self.volume_chart,
            self.oi_put_bars[chain_symbol], f"{symbol} プット建玉",
        )
        self._register_legend(
            chain_symbol, self.iv_diff_chart,
            self.iv_diff_pos_bars[chain_symbol], symbol,
        )
        self._register_legend(
            chain_symbol, self.iv_diff_chart,
            self.iv_level_bars[chain_symbol], f"{symbol} 面の上下",
        )
        self._register_legend(
            chain_symbol, self.iv_diff_chart,
            self.iv_slide_bars[chain_symbol], f"{symbol} 滑り",
        )

    def _register_legend(self, chain_symbol: str, plot, item, label: str) -> None:
        """Remember one legend entry so it can be re-added on demand."""
        self._legend_entries.setdefault(chain_symbol, []).append((plot, item, label))

    def _rebuild_legends(self) -> None:
        """Rebuild every legend with only the checked 限月 in it.

        pyqtgraph keeps a legend row even when its curve is hidden, so the
        unchecked 限月 left a column of ⊘ icons behind; clearing and re-adding
        is the way to make a row actually disappear.
        """
        for plot in (self.impv_chart, self.volume_chart, self.iv_diff_chart):
            legend = getattr(plot, "legend", None)
            if legend is not None:
                legend.clear()

        for chain_symbol in sorted(self._legend_entries):
            checkbox = self.chain_checks.get(chain_symbol)
            if checkbox is not None and not checkbox.isChecked():
                continue
            for plot, item, label in self._legend_entries[chain_symbol]:
                if plot is self.volume_chart and not self._volume_legend_wanted(item):
                    # 中段パネルは出来高か建玉のどちらかしか描かない。描いて
                    # いない方を凡例に残すと、⊘ のアイコンだけが並ぶ。
                    continue
                legend = getattr(plot, "legend", None)
                if legend is not None:
                    legend.addItem(item, label)

    def _volume_legend_wanted(self, item: pg.BarGraphItem) -> bool:
        """そのバーが、いま選ばれている中段パネルのモードのものか。"""
        is_volume_bar: bool = any(
            item is bar for bar in self.total_volume_bars.values()
        )
        if self.volume_mode() == "volume":
            return is_volume_bar
        return not is_volume_bar

    def update_curve_data(self) -> None:
        """"""
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        prev_day_data: PreviousDayOptionData = self.option_engine.prev_day_option

        max_volumes: float = 0.0
        max_iv_diff_pos: float = 0.0
        min_iv_diff_neg: float = 0.0
        # 建玉系モードの縦軸。前日比・前週比はマイナスにもなる。
        mode: str = self.volume_mode()
        oi_max: float = 0.0
        oi_min: float = 0.0
        self._volume_bar_hits = []

        # First, calculate max values from selected chains for text label offsetting
        for chain in portfolio.chains.values():
            if not self.chain_checks[chain.chain_symbol].isChecked():
                continue

            calls: list[OptionData] = list(chain.calls.values())
            calls.sort(key=lambda x: x.strike_price)
            call_strikes = [c.strike_price for c in calls]
            call_volumes = [c.tick.volume if c.tick else 0 for c in calls]
            call_mid_impv = [c.mid_impv * 100 for c in calls]

            puts: list[OptionData] = list(chain.puts.values())
            puts.sort(key=lambda x: x.strike_price)
            put_strikes = [p.strike_price for p in puts]
            put_volumes = [p.tick.volume if p.tick else 0 for p in puts]
            put_mid_impv = [p.mid_impv * 100 for p in puts]

            all_strikes = sorted(list(set(call_strikes + put_strikes)))

            # Calculate total volumes
            call_volume_map = {s: v for s, v in zip(call_strikes, call_volumes)}
            put_volume_map = {s: v for s, v in zip(put_strikes, put_volumes)}
            total_volumes = [call_volume_map.get(s, 0) + put_volume_map.get(s, 0) for s in all_strikes]
            if total_volumes:
                max_volumes = max(max_volumes, max(total_volumes))

            if mode != "volume":
                oi_call_map, oi_put_map = self._open_interest_series(chain, mode)
                oi_values: list[float] = list(oi_call_map.values()) + list(oi_put_map.values())
                if oi_values:
                    oi_max = max(oi_max, max(oi_values))
                    oi_min = min(oi_min, min(oi_values))

            # Calculate IV difference
            prev_call_ivs: list = []
            prev_put_ivs: list = []
            if prev_day_data:
                dt: datetime = datetime.now(DB_TZ)
                prev_call_data, prev_put_data = prev_day_data.get_prev_day_iv_curve(dt, chain)
                prev_call_ivs = [prev_call_data.get(s, 0) * 100 for s in call_strikes]
                prev_put_ivs = [prev_put_data.get(s, 0) * 100 for s in put_strikes]

            prev_call_iv_map = {s: v for s, v in zip(call_strikes, prev_call_ivs)}
            prev_put_iv_map = {s: v for s, v in zip(put_strikes, prev_put_ivs)}
            # 前日比IVには、Δが小さく値段も安い遠いOTMは入れない（数円の
            # 気配でIVが大きく振れ、棒も縦軸も振り回されるため）。
            iv_diff_skip_c: set = {c.strike_price for c in calls if self._iv_diff_excluded(c)}
            iv_diff_skip_p: set = {p.strike_price for p in puts if self._iv_diff_excluded(p)}
            call_mid_impv_map = {
                s: v for s, v in zip(call_strikes, call_mid_impv) if s not in iv_diff_skip_c
            }
            put_mid_impv_map = {
                s: v for s, v in zip(put_strikes, put_mid_impv) if s not in iv_diff_skip_p
            }

            iv_diff_heights = []
            for strike in all_strikes:
                call_iv = call_mid_impv_map.get(strike, 0)
                put_iv = put_mid_impv_map.get(strike, 0)
                prev_call_iv = prev_call_iv_map.get(strike, 0)
                prev_put_iv = prev_put_iv_map.get(strike, 0)
                has_call = call_iv > 0
                has_put = put_iv > 0
                current_iv = 0
                prev_iv = 0

                if has_call and has_put:
                    current_iv = (call_iv + put_iv) / 2.0
                    p_count = 0
                    p_sum = 0
                    if prev_call_iv > 0:
                        p_sum += prev_call_iv
                        p_count += 1
                    if prev_put_iv > 0:
                        p_sum += prev_put_iv
                        p_count += 1
                    if p_count > 0:
                        prev_iv = p_sum / p_count
                elif has_call:
                    current_iv = call_iv
                    prev_iv = prev_call_iv
                elif has_put:
                    current_iv = put_iv
                    prev_iv = prev_put_iv
                else:
                    continue

                if prev_iv != 0:
                    iv_diff_heights.append(current_iv - prev_iv)

            pos_heights = [h for h in iv_diff_heights if h >= 0]
            neg_heights = [h for h in iv_diff_heights if h < 0]

            if pos_heights:
                max_iv_diff_pos = max(max_iv_diff_pos, max(pos_heights))
            if neg_heights:
                min_iv_diff_neg = min(min_iv_diff_neg, min(neg_heights))

        # 縦軸の範囲はラベルを置く前に決めておく。逃がし量を「縦軸の幅の
        # 何%」で測るため（エントリー判定と同じ）。最大値に対する割合だと、
        # 棒が短い行使価格で数字だけが遠くに浮いてしまう。
        padding_pos: float = max_iv_diff_pos * 0.5 if max_iv_diff_pos > 0 else 0.5
        padding_neg: float = abs(min_iv_diff_neg * 0.5) if min_iv_diff_neg < 0 else 0.5
        y_max_iv: float = max_iv_diff_pos + padding_pos
        y_min_iv: float = min_iv_diff_neg - padding_neg
        if y_min_iv >= y_max_iv:
            y_min_iv = -5.0
            y_max_iv = 5.0
        # 棒の先から数字までの隙間と、次の行までの送り幅。
        iv_label_pad: float = (y_max_iv - y_min_iv) * 0.012
        iv_label_row: float = (y_max_iv - y_min_iv) * 0.038
        # 置いた数字がどこまで届いたか。最後に縦軸をそこまで広げる。棒の高さ
        # だけで決めると、外に出した数字が上下で切れる。
        label_top: float = y_max_iv
        label_bottom: float = y_min_iv

        # いま数字を置いている限月を表示しているか。チェックを外した限月も
        # 棒と数字は一度描いてから隠しているだけなので、これで弾かないと
        # 見えない数字のぶんまで縦軸が伸びる。
        label_chain_shown: bool = True

        def _note_label(y: float, anchor_y: int) -> None:
            """数字1行ぶんの占める範囲を縦軸の要求に取り込む。

            表示していない限月の数字は数えない（棒の高さの最大・最小も
            同じようにチェックの入った限月だけで数えている）。
            """
            nonlocal label_top, label_bottom
            if not label_chain_shown:
                return
            if anchor_y:
                label_top = max(label_top, y + iv_label_row)
            else:
                label_bottom = min(label_bottom, y - iv_label_row)

        text_offset_scale: float = 6.0/15.0

        for chain in portfolio.chains.values():
            label_chain_shown = self._chain_shown(chain.chain_symbol)
            text_offset_scale = text_offset_scale - 1.0/15.0
            # Clear previous text items for IV diff chart
            for text_item in self.iv_diff_pos_text_items[chain.chain_symbol]:
                self.iv_diff_chart.removeItem(text_item)
            self.iv_diff_pos_text_items[chain.chain_symbol].clear()

            for text_item in self.iv_diff_neg_text_items[chain.chain_symbol]:
                self.iv_diff_chart.removeItem(text_item)
            self.iv_diff_neg_text_items[chain.chain_symbol].clear()

            # Clear previous text items for Volume chart
            for text_item in self.total_volume_text_items[chain.chain_symbol]:
                self.volume_chart.removeItem(text_item)
            self.total_volume_text_items[chain.chain_symbol].clear()

            # Get call data
            call_mid_impv: list = []
            call_bid_impv: list = []
            call_ask_impv: list = []
            # pricing_impv: list = []
            call_strikes: list = []
            call_volumes: list = []

            calls: list[OptionData] = list(chain.calls.values())
            calls.sort(key=lambda x: x.strike_price)

            for call in calls:
                mid_impv = call.mid_impv * 100
                bid_impv = call.bid_impv * 100
                ask_impv = call.ask_impv * 100

                call_mid_impv.append(mid_impv if mid_impv else np.nan)
                call_bid_impv.append(bid_impv if bid_impv else np.nan)
                call_ask_impv.append(ask_impv if ask_impv else np.nan)

                # pricing_impv.append(call.pricing_impv * 100)
                call_strikes.append(call.strike_price)

                if call.tick:
                    call_volumes.append(call.tick.volume)
                else:
                    call_volumes.append(0)

            # Get put data
            put_mid_impv: list = []
            put_bid_impv: list = []
            put_ask_impv: list = []
            put_strikes: list = []
            put_volumes: list = []

            puts: list[OptionData] = list(chain.puts.values())
            puts.sort(key=lambda x: x.strike_price)

            for put in puts:
                mid_impv = put.mid_impv * 100
                bid_impv = put.bid_impv * 100
                ask_impv = put.ask_impv * 100

                put_mid_impv.append(mid_impv if mid_impv else np.nan)
                put_bid_impv.append(bid_impv if bid_impv else np.nan)
                put_ask_impv.append(ask_impv if ask_impv else np.nan)
                put_strikes.append(put.strike_price)

                if put.tick:
                    put_volumes.append(put.tick.volume)
                else:
                    put_volumes.append(0)

            # Get previous day iv
            prev_call_ivs: list = []
            prev_put_ivs: list = []
            if prev_day_data:
                dt: datetime = datetime.now(DB_TZ)

                prev_call_data, prev_put_data = prev_day_data.get_prev_day_iv_curve(dt, chain)

                for strike in call_strikes:
                    iv = prev_call_data.get(strike, 0)
                    prev_call_ivs.append(iv * 100 if iv else np.nan)

                for strike in put_strikes:
                    iv = prev_put_data.get(strike, 0)
                    prev_put_ivs.append(iv * 100 if iv else np.nan)

            # Calculate IV difference
            iv_diff_strikes = []
            iv_diff_heights = []
            today_iv_map: dict[float, float] = {}
            prev_iv_map: dict[float, float] = {}

            all_strikes = sorted(list(set(call_strikes + put_strikes)))
            prev_call_iv_map = {s: v for s, v in zip(call_strikes, prev_call_ivs)}
            prev_put_iv_map = {s: v for s, v in zip(put_strikes, prev_put_ivs)}
            # 前日比IVには、Δが小さく値段も安い遠いOTMは入れない（数円の
            # 気配でIVが大きく振れ、棒も縦軸も振り回されるため）。
            iv_diff_skip_c: set = {c.strike_price for c in calls if self._iv_diff_excluded(c)}
            iv_diff_skip_p: set = {p.strike_price for p in puts if self._iv_diff_excluded(p)}
            call_mid_impv_map = {
                s: v for s, v in zip(call_strikes, call_mid_impv) if s not in iv_diff_skip_c
            }
            put_mid_impv_map = {
                s: v for s, v in zip(put_strikes, put_mid_impv) if s not in iv_diff_skip_p
            }

            for strike in all_strikes:
                call_iv = call_mid_impv_map.get(strike, 0)
                put_iv = put_mid_impv_map.get(strike, 0)
                prev_call_iv = prev_call_iv_map.get(strike, 0)
                prev_put_iv = prev_put_iv_map.get(strike, 0)

                has_call = call_iv > 0
                has_put = put_iv > 0

                current_iv = 0
                prev_iv = 0

                if has_call and has_put:
                    current_iv = (call_iv + put_iv) / 2.0

                    p_count = 0
                    p_sum = 0
                    if prev_call_iv > 0:
                        p_sum += prev_call_iv
                        p_count += 1
                    if prev_put_iv > 0:
                        p_sum += prev_put_iv
                        p_count += 1
                    if p_count > 0:
                        prev_iv = p_sum / p_count

                elif has_call:
                    current_iv = call_iv
                    prev_iv = prev_call_iv
                elif has_put:
                    current_iv = put_iv
                    prev_iv = prev_put_iv
                else:
                    continue

                if current_iv > 0:
                    today_iv_map[strike] = current_iv
                if prev_iv != 0:
                    prev_iv_map[strike] = prev_iv
                    iv_diff_strikes.append(strike)
                    iv_diff_heights.append(current_iv - prev_iv)

            iv_diff_data = list(zip(iv_diff_strikes, iv_diff_heights))
            iv_diff_data.sort(key=lambda item: abs(item[1]), reverse=True)

            pos_strikes = []
            pos_heights = []
            neg_strikes = []
            neg_heights = []

            for strike, height in iv_diff_data:
                if height >= 0:
                    pos_strikes.append(strike)
                    pos_heights.append(height)
                else:
                    neg_strikes.append(strike)
                    neg_heights.append(height)

            # Plot curves
            def set_curve_data(curve, x_data, y_data):
                if not y_data or np.all(np.isnan(np.array(y_data, dtype=float))):
                    curve.setData(x=[], y=[])
                else:
                    curve.setData(x=x_data, y=y_data)

            set_curve_data(self.call_mid_curves[chain.chain_symbol], call_strikes, call_mid_impv)
            set_curve_data(self.call_bid_curves[chain.chain_symbol], call_strikes, call_bid_impv)
            set_curve_data(self.call_ask_curves[chain.chain_symbol], call_strikes, call_ask_impv)
            set_curve_data(self.put_mid_curves[chain.chain_symbol], put_strikes, put_mid_impv)
            set_curve_data(self.put_bid_curves[chain.chain_symbol], put_strikes, put_bid_impv)
            set_curve_data(self.put_ask_curves[chain.chain_symbol], put_strikes, put_ask_impv)

            # self.pricing_curves[chain.chain_symbol].setData(
            #     y=pricing_impv,
            #     x=call_strikes
            # )

            if prev_call_ivs and prev_put_ivs:
                set_curve_data(self.prev_call_curves[chain.chain_symbol], call_strikes, prev_call_ivs)
                set_curve_data(self.prev_put_curves[chain.chain_symbol], put_strikes, prev_put_ivs)

            # Update ERIS strike lines
            symbol = chain.chain_symbol.split(".")[0]
            if chain.eris_p_strike is not None:
                line = self.eris_p_strike_lines[chain.chain_symbol]
                line.setPos(chain.eris_p_strike)
                delta_text = f"{chain.eris_p_delta:.3f}" if chain.eris_p_delta is not None else "N/A"
                iv_text = f"{chain.eris_p_iv:.3f}" if chain.eris_p_iv is not None else "N/A"
                price_text = f"{chain.eris_p_price:.0f}" if chain.eris_p_price is not None else "N/A"
                spread_text = f" 差{chain.eris_p_spread:.0f}" if chain.eris_p_spread is not None else ""
                line.label.setText(f"PΔ{delta_text} IV{iv_text} ¥{price_text}{spread_text}")
                line.show()
            else:
                self.eris_p_strike_lines[chain.chain_symbol].hide()

            if chain.eris_c_strike is not None:
                line = self.eris_c_strike_lines[chain.chain_symbol]
                line.setPos(chain.eris_c_strike)
                delta_text = f"{chain.eris_c_delta:.3f}" if chain.eris_c_delta is not None else "N/A"
                iv_text = f"{chain.eris_c_iv:.3f}" if chain.eris_c_iv is not None else "N/A"
                price_text = f"{chain.eris_c_price:.0f}" if chain.eris_c_price is not None else "N/A"
                spread_text = f" 差{chain.eris_c_spread:.0f}" if chain.eris_c_spread is not None else ""
                line.label.setText(f"CΔ{delta_text} IV{iv_text} ¥{price_text}{spread_text}")
                line.show()
            else:
                self.eris_c_strike_lines[chain.chain_symbol].hide()

            if chain.delta002_p_strike is not None:
                line = self.delta002_p_strike_lines[chain.chain_symbol]
                line.setPos(chain.delta002_p_strike)
                delta_text = f"{chain.delta002_p_delta:.3f}" if chain.delta002_p_delta is not None else "N/A"
                iv_text = f"{chain.delta002_p_iv:.3f}" if chain.delta002_p_iv is not None else "N/A"
                price_text = f"{chain.delta002_p_price:.0f}" if chain.delta002_p_price is not None else "N/A"
                spread_text = f" 差{chain.delta002_p_spread:.0f}" if chain.delta002_p_spread is not None else ""
                line.label.setText(f"PΔ{delta_text} IV{iv_text} ¥{price_text}{spread_text}")
                line.show()
            else:
                self.delta002_p_strike_lines[chain.chain_symbol].hide()

            if chain.delta002_c_strike is not None:
                line = self.delta002_c_strike_lines[chain.chain_symbol]
                line.setPos(chain.delta002_c_strike)
                delta_text = f"{chain.delta002_c_delta:.3f}" if chain.delta002_c_delta is not None else "N/A"
                iv_text = f"{chain.delta002_c_iv:.3f}" if chain.delta002_c_iv is not None else "N/A"
                price_text = f"{chain.delta002_c_price:.0f}" if chain.delta002_c_price is not None else "N/A"
                spread_text = f" 差{chain.delta002_c_spread:.0f}" if chain.delta002_c_spread is not None else ""
                line.label.setText(f"CΔ{delta_text} IV{iv_text} ¥{price_text}{spread_text}")
                line.show()
            else:
                self.delta002_c_strike_lines[chain.chain_symbol].hide()


            # ---- one strike either side of the Δ0.1 put / call ----------
            for text_item in self.eris_neighbor_labels[chain.chain_symbol]:
                self.impv_chart.removeItem(text_item)
            self.eris_neighbor_labels[chain.chain_symbol].clear()

            # Borrow the font straight off the eris strike line's own label so
            # the two always match, whatever pyqtgraph's default turns out to be.
            eris_label = self.eris_p_strike_lines[chain.chain_symbol].label
            eris_text_item = getattr(eris_label, "textItem", None)
            neighbor_font = (
                eris_text_item.font() if eris_text_item is not None else QtGui.QFont()
            )
            neighbor_color = self.chain_colors[chain.chain_symbol]

            def _neighbor_text(opt: OptionData, tag: str) -> str:
                delta: float = opt.theo_delta / opt.size if opt.size else 0.0
                parts: list[str] = [f"{tag}Δ{delta:.3f}", f"IV{opt.mid_impv * 100:.1f}"]
                tick = opt.tick
                if tick and tick.bid_price_1 and tick.ask_price_1:
                    mid: float = (tick.bid_price_1 + tick.ask_price_1) / 2
                    parts.append(f"¥{mid:.0f}")
                    parts.append(f"差{tick.ask_price_1 - tick.bid_price_1:.0f}")
                return " ".join(parts)

            for options, eris_strike, tag in (
                (chain.puts, chain.eris_p_strike, "P"),
                (chain.calls, chain.eris_c_strike, "C"),
            ):
                if not eris_strike:
                    continue
                sorted_opts: list[OptionData] = sorted(
                    options.values(), key=lambda o: o.strike_price
                )
                strikes_all: list[float] = [o.strike_price for o in sorted_opts]
                if eris_strike not in strikes_all:
                    continue
                center: int = strikes_all.index(eris_strike)
                for j in (center - 1, center + 1):
                    if j < 0 or j >= len(sorted_opts):
                        continue
                    opt = sorted_opts[j]
                    if not opt.mid_impv:
                        continue
                    label_item = pg.TextItem(
                        text=_neighbor_text(opt, tag),
                        color=neighbor_color,
                        anchor=(0.5, 1),        # sits just above the point
                    )
                    label_item.setFont(neighbor_font)
                    label_item.setPos(opt.strike_price, opt.mid_impv * 100)
                    # 本来の位置＝その行使価格の点。重なりをほどくときは毎回
                    # ここへ戻してから測り直す（前回ずらした位置から積み上げ
                    # ると、呼ぶたびに上がっていく）。
                    label_item.base_data_pos = (
                        opt.strike_price, opt.mid_impv * 100
                    )
                    label_item.setZValue(5)
                    self.impv_chart.addItem(label_item)
                    self.eris_neighbor_labels[chain.chain_symbol].append(label_item)

            # Update ATM strike line
            if chain.atm_price:
                self.atm_strike_lines[chain.chain_symbol].setPos(chain.atm_price)
                self.atm_strike_lines[chain.chain_symbol].show()
            else:
                self.atm_strike_lines[chain.chain_symbol].hide()

            # Load previous day futures close first (needed for the 先物 line's
            # 前日差 label below and for the 前日先物 line).
            # Key the cache by SESSION, not by calendar date. The night
            # session that opens at 17:00 belongs to the NEXT trading day, so
            # the previous-day close changes there — a date key only flipped at
            # midnight and left this line showing yesterday's value all evening.
            now_dt: datetime = datetime.now(DB_TZ)
            session_dt: datetime = (
                now_dt + timedelta(days=1) if now_dt.hour >= 17 else now_dt
            )
            session_key: str = session_dt.strftime("%Y-%m-%d")
            if self._prev_underlying_loaded_date != session_key:
                self.prev_underlying_prices.clear()
                self._prev_underlying_loaded_date = session_key

            # 前日終値はティックが持っている（kabus の PreviousClose）。夜間に入れば
            # 17:00 でその場で切り替わるので、まずこちらを見る。DBの分足は
            # 記録が止まっている（休場モード・行情切れ等）と古い値のままになるので、
            # ティックが無いときだけの控えにする。
            underlying_data = getattr(chain, "underlying", None)
            tick_prev_close: float = 0.0
            if underlying_data is not None and underlying_data.tick:
                tick_prev_close = underlying_data.tick.pre_close or 0.0

            if tick_prev_close:
                self.prev_underlying_prices[chain.chain_symbol] = tick_prev_close
            elif chain.chain_symbol not in self.prev_underlying_prices:
                prev_price = self._load_prev_day_futures_close(chain.chain_symbol)
                if prev_price is not None:
                    self.prev_underlying_prices[chain.chain_symbol] = prev_price

            prev_price = self.prev_underlying_prices.get(chain.chain_symbol)

            # Update underlying (current futures) price line
            underlying_price = None
            if calls:
                underlying_price = calls[0].underlying.mid_price
            elif puts:
                underlying_price = puts[0].underlying.mid_price

            if underlying_price:
                line = self.underlying_price_lines[chain.chain_symbol]
                line.setPos(underlying_price)
                symbol = chain.chain_symbol.split(".")[0]
                label_text: str = f"{symbol} 先物: {underlying_price:.0f}"
                if prev_price:
                    diff: float = underlying_price - prev_price
                    label_text += f" (前日差: {diff:+.0f})"
                line.label.setText(label_text)
                line.show()
            else:
                self.underlying_price_lines[chain.chain_symbol].hide()

            # Update previous day futures close line
            if prev_price:
                prev_line = self.prev_underlying_price_lines[chain.chain_symbol]
                prev_line.setPos(prev_price)
                symbol = chain.chain_symbol.split(".")[0]
                prev_line.label.setText(f"{symbol} 前日先物: {prev_price:.0f}")
                prev_line.show()
            else:
                self.prev_underlying_price_lines[chain.chain_symbol].hide()

            # Calculate strike_step
            strike_step = 0
            if len(all_strikes) > 1:
                all_strikes.sort() # Ensure sorted to correctly calculate step
                strike_step = all_strikes[1] - all_strikes[0]

            # Update volume bars
            volume_strikes = sorted(list(set(call_strikes + put_strikes)))
            call_volume_map = {s: v for s, v in zip(call_strikes, call_volumes)}
            put_volume_map = {s: v for s, v in zip(put_strikes, put_volumes)}

            total_volumes = []
            for s in volume_strikes:
                total_vol = call_volume_map.get(s, 0) + put_volume_map.get(s, 0)
                total_volumes.append(total_vol)

            volume_data = list(zip(volume_strikes, total_volumes))
            volume_data.sort(key=lambda item: item[1], reverse=True)
            sorted_volume_strikes = [item[0] for item in volume_data]
            sorted_total_volumes = [item[1] for item in volume_data]

            bar_width = strike_step * 0.25 if strike_step else 100

            chain_color = self.chain_colors[chain.chain_symbol]
            font = QtGui.QFont()
            font.setPointSize(8)

            self._volume_bar_width = bar_width
            if mode == "volume":
                self.total_volume_bars[chain.chain_symbol].setOpts(
                    x=sorted_volume_strikes, height=sorted_total_volumes, width=bar_width
                )
                # 出来高はコールとプットを足した1本なので、押されたら両方出す。
                for strike in sorted_volume_strikes:
                    self._volume_bar_hits.append(
                        (strike, chain.chain_symbol, strike, 0)
                    )

                # Calculate dynamic offset based on the maximum volume
                if max_volumes > 0:
                    volume_text_offset = max_volumes * text_offset_scale
                else:
                    volume_text_offset = 20 # Default offset

                for strike, volume in zip(sorted_volume_strikes, sorted_total_volumes):
                    if volume == 0:
                        continue
                    text_item = pg.TextItem(
                        text=f"{volume:.0f}",
                        color=chain_color,
                        anchor=(0.5, 0)
                    )
                    text_item.setFont(font)
                    text_item.setPos(strike, volume + volume_text_offset) # Position with dynamic offset
                    self.volume_chart.addItem(text_item)
                    self.total_volume_text_items[chain.chain_symbol].append(text_item)
            else:
                # 建玉はコールとプットを合算せず、行使価格の右と左に並べる。
                # 同じ行使価格でも残高は大きく違うので、合計では読めない。
                oi_call_map, oi_put_map = self._open_interest_series(chain, mode)
                half: float = bar_width / 2.0
                call_x: list = sorted(oi_call_map)
                put_x: list = sorted(oi_put_map)
                self.oi_call_bars[chain.chain_symbol].setOpts(
                    x=[k + half for k in call_x],
                    height=[oi_call_map[k] for k in call_x],
                    width=bar_width,
                )
                self.oi_put_bars[chain.chain_symbol].setOpts(
                    x=[k - half for k in put_x],
                    height=[oi_put_map[k] for k in put_x],
                    width=bar_width,
                )
                for strike in call_x:
                    self._volume_bar_hits.append(
                        (strike + half, chain.chain_symbol, strike, 1)
                    )
                for strike in put_x:
                    self._volume_bar_hits.append(
                        (strike - half, chain.chain_symbol, strike, -1)
                    )

                span: float = max(abs(oi_max), abs(oi_min)) or 1.0
                oi_text_offset: float = span * text_offset_scale
                # 出来高と違って建玉はほぼ全行使価格に付くので、全部に数字を
                # 添えると200pxの帯が文字で埋まる。目立つものだけ書く。
                labelled: set = set()
                for table in (oi_call_map, oi_put_map):
                    labelled.update(
                        sorted(table, key=lambda k: abs(table[k]), reverse=True)[
                            : self.OI_LABEL_COUNT
                        ]
                    )
                for xs, table, offset in (
                    (call_x, oi_call_map, half),
                    (put_x, oi_put_map, -half),
                ):
                    for strike in xs:
                        if strike not in labelled:
                            continue
                        value: float = table[strike]
                        if not value:
                            continue
                        above: bool = value >= 0
                        text_item = pg.TextItem(
                            text=f"{value:+,.0f}" if mode != "oi" else f"{value:,.0f}",
                            color=chain_color,
                            anchor=(0.5, 0 if above else 1),
                        )
                        text_item.setFont(font)
                        text_item.setPos(
                            strike + offset,
                            value + (oi_text_offset if above else -oi_text_offset),
                        )
                        self.volume_chart.addItem(text_item)
                        self.total_volume_text_items[chain.chain_symbol].append(text_item)

            bar_width_diff = bar_width
            self.iv_diff_pos_bars[chain.chain_symbol].setOpts(x=pos_strikes, height=pos_heights, width=bar_width_diff)
            self.iv_diff_neg_bars[chain.chain_symbol].setOpts(x=neg_strikes, height=neg_heights, width=bar_width_diff)

            # ---- IV分解: 前日比IV = 面の上下 + 滑り -------------------------
            # For a strike K held from yesterday to today:
            #   moneyness yesterday  m      = K / F_prev
            #   same moneyness today K_same = m * F_today
            #   面の上下 = IV_today(K_same) - IV_prev(K)   (curve level move)
            #   滑り     = IV_today(K)      - IV_today(K_same)  (move along it)
            # The two sum to IV_today(K) - IV_prev(K), i.e. the bar above.
            level_x: list[float] = []
            level_h: list[float] = []
            slide_y0: list[float] = []
            slide_h: list[float] = []
            # 前日IV + 面の上下 = today's IV read at the strike that has the same
            # moneyness K/F as this strike had yesterday, i.e. the curve with
            # the futures move undone. Named apart from the interpolation's own
            # curve_x, which holds today's quoted strikes.
            level_curve_x: list[float] = []
            level_curve_y: list[float] = []
            if self.decomp_check.isChecked() and prev_price and underlying_price:
                curve_x: list[float] = sorted(today_iv_map.keys())

                def _iv_today_at(k: float) -> float | None:
                    """Today's blended IV at any strike, linearly interpolated."""
                    if len(curve_x) < 2 or k < curve_x[0] or k > curve_x[-1]:
                        return None
                    for a, b in zip(curve_x, curve_x[1:]):
                        if a <= k <= b:
                            if b == a:
                                return today_iv_map[a]
                            va, vb = today_iv_map[a], today_iv_map[b]
                            return va + (vb - va) * (k - a) / (b - a)
                    return None

                for strike in sorted(prev_iv_map.keys()):
                    if strike not in today_iv_map:
                        continue
                    k_same: float = strike / prev_price * underlying_price
                    iv_same = _iv_today_at(k_same)
                    if iv_same is None:
                        continue
                    level: float = iv_same - prev_iv_map[strike]
                    slide: float = today_iv_map[strike] - iv_same
                    level_x.append(strike)
                    level_h.append(level)
                    slide_y0.append(level)
                    slide_h.append(slide)
                    level_curve_x.append(strike)
                    level_curve_y.append(iv_same)

            # Stacked: 面の上下 from zero, then 滑り on top of it, so the bar
            # as a whole still reads as 前日比IV.
            if level_curve_x:
                self.level_curves[chain.chain_symbol].setData(
                    x=level_curve_x, y=level_curve_y
                )
            else:
                self.level_curves[chain.chain_symbol].setData(x=[], y=[])

            self.iv_level_bars[chain.chain_symbol].setOpts(
                x=level_x, height=level_h, y0=[0.0] * len(level_x),
                width=bar_width_diff * 0.9,
            )
            self.iv_slide_bars[chain.chain_symbol].setOpts(
                x=level_x, height=slide_h, y0=slide_y0,
                width=bar_width_diff * 0.9,
            )

            # Draw the SMALLER of the two last, so a thin segment is never
            # covered by the other one's edge.
            #
            # 面の上下と滑りは符号が逆になることが多い（先物が上げればスキューを
            # 滑り降りる）。その場合 0→level と level→level+slide は重なるので、
            # 上になる方を不透明のままにすると、下の段（例えば -1.05 まで伸びている
            # 緑）がほとんど見えなくなる。前面の段だけ半透明にして、重なった
            # 区間を透かせる（枠線は両方とも不透明のままなので各段の範囲は読める）。
            def _mag(values: list[float]) -> float:
                return sum(abs(v) for v in values) / len(values) if values else 0.0

            level_bar_item = self.iv_level_bars[chain.chain_symbol]
            slide_bar_item = self.iv_slide_bars[chain.chain_symbol]
            if _mag(level_h) <= _mag(slide_h):
                front, front_rgb = level_bar_item, LEVEL_RGB
                back, back_rgb = slide_bar_item, SLIDE_RGB
            else:
                front, front_rgb = slide_bar_item, SLIDE_RGB
                back, back_rgb = level_bar_item, LEVEL_RGB
            back.setZValue(1)
            front.setZValue(2)
            back.setOpts(brush=pg.mkBrush(color=back_rgb + (255,)))
            front.setOpts(brush=pg.mkBrush(color=front_rgb + (DECOMP_FRONT_ALPHA,)))

            # Add text labels for IV diff bars
            chain_color = self.chain_colors[chain.chain_symbol]
            font = QtGui.QFont()
            font.setPointSize(8) # Smaller font size for better fit

            if self.decomp_check.isChecked():
                # IV分解中は前日比の棒を隠しているので、その数値もここで出す。
                # 合計（＝前日比IV）と 面の上下 の2つ。滑りは差なので出さない。
                #
                # 面の上下と滑りは符号が逆になることが多く、その場合 棒は0を
                # またいで上下どちらにも伸びる。だから「棒の先から外へ」では
                # なく、数字ごとに「自分の棒が伸びている側の外」に置く:
                #   同符号 … 同じ側に2行（外側が合計、内側が面の上下）
                #   異符号 … 上下に分かれる（緑は緑の棒の側、合計は滑りの側）
                # どちらでも数字が棒の上に乗らない。
                for strike, level, slide in zip(level_x, level_h, slide_h):
                    total: float = level + slide
                    # この行使価格の棒全体が占める範囲
                    high: float = max(0.0, level, total)
                    low: float = min(0.0, level, total)

                    # 外から順に 合計 / 面の上下 / 滑り。色は棒と同じにして、
                    # どの数字がどの段のものか一目で分かるようにする。
                    upper: list = []
                    lower: list = []
                    for value, text, color in (
                        (total, f"{total:+.2f}", TOTAL_RGB),
                        (level, f"（{level:+.2f}）", LEVEL_RGB),
                        (slide, f"[{slide:+.2f}]", SLIDE_RGB),
                    ):
                        (upper if value >= 0 else lower).append((text, color))

                    placed: list = [
                        (upper, high, iv_label_pad, 1),
                        (lower, low, -iv_label_pad, 0),
                    ]
                    for items, edge, gap, anchor_y in placed:
                        for index, (text, color) in enumerate(items):
                            # 先頭（合計）を一番外の行にする
                            step: int = len(items) - 1 - index
                            y: float = edge + gap + iv_label_row * step * (
                                1 if anchor_y else -1
                            )
                            item = pg.TextItem(
                                text=text, color=color, anchor=(0.5, anchor_y)
                            )
                            item.setFont(font)
                            item.setPos(strike, y)
                            item.setZValue(5)
                            self.iv_diff_chart.addItem(item)
                            self.iv_diff_pos_text_items[chain.chain_symbol].append(item)
                            _note_label(y, anchor_y)

            # 分解OFFのときは棒1本なので、その先のすぐ外に数字を置く。
            # anchor の y は「文字のどこを指定座標に合わせるか」で、1=下端、
            # 0=上端。上向きの棒は文字の下端を棒の先に合わせると上に出る。
            for strike, height in (
                [] if self.decomp_check.isChecked() else zip(pos_strikes, pos_heights)
            ):
                text_item = pg.TextItem(
                    # 分解中の3行と同じ書式（符号つき・%なし）。色だけは棒と
                    # 同じ限月の色のままにして、どの限月かを示す。
                    text=f"{height:+.2f}",
                    color=chain_color,
                    anchor=(0.5, 1),    # 文字の下端を棒の先に = 棒の上に出る
                )
                text_item.setFont(font)
                text_item.setPos(strike, height + iv_label_pad)
                self.iv_diff_chart.addItem(text_item)
                self.iv_diff_pos_text_items[chain.chain_symbol].append(text_item)
                _note_label(height + iv_label_pad, 1)

            for strike, height in (
                [] if self.decomp_check.isChecked() else zip(neg_strikes, neg_heights)
            ):
                text_item = pg.TextItem(
                    text=f"{height:+.2f}",
                    color=chain_color,
                    anchor=(0.5, 0),    # 文字の上端を棒の先に = 棒の下に出る
                )
                text_item.setFont(font)
                text_item.setPos(strike, height - iv_label_pad)
                self.iv_diff_chart.addItem(text_item)
                self.iv_diff_neg_text_items[chain.chain_symbol].append(text_item)
                _note_label(height - iv_label_pad, 0)

        # Set Y-range for volume chart to provide padding for text labels
        if mode == "volume":
            y_max_volume = max_volumes * 1.5 if max_volumes > 0 else 10
            self.volume_chart.setYRange(0, y_max_volume)
        elif mode == "oi":
            self.volume_chart.setYRange(0, oi_max * 1.5 if oi_max > 0 else 10)
        else:
            # 前日比・前週比は0をまたぐので、上下に同じだけ余白を取る。
            span = max(abs(oi_max), abs(oi_min))
            pad = span * 0.5 if span > 0 else 10
            self.volume_chart.setYRange(oi_min - pad, oi_max + pad)

        # 範囲はラベルを置く前に仮決めし、実際に置いた数字の端まで広げる。
        # IV分解では棒が 面の上下 と 合計 の両方向に伸びるので、前日比の
        # 最大・最小だけでは足りない。
        # IVのσ帯: 表示中の限月のうち先頭（期近）の ATM IV を使う。±0.5σ は
        # 常に見えるよう縦軸に入れ、±1.0σ 以上は軸に収まるときだけ出す
        # （エントリー判定と同じ。軸をそれらに合わせて広げはしない）。
        sigma_unit: float = 0.0     # 1σ（IVポイント）
        for chain in portfolio.chains.values():
            if self._chain_shown(chain.chain_symbol) and chain.atm_impv:
                sigma_unit = chain.atm_impv * 100 / (252 ** 0.5)
                break
        if sigma_unit > 0:
            sigma_half: float = sigma_unit * 0.5
            label_top = max(label_top, sigma_half + iv_label_row)
            label_bottom = min(label_bottom, -sigma_half - iv_label_row)
        self.iv_diff_chart.setYRange(label_bottom, label_top)

        # 先物のσ縦線: 同じ限月（表示中の先頭）の前日先物と ATM IV で引く。
        self._fut_sigma_prices = {}
        for chain in portfolio.chains.values():
            if not self._chain_shown(chain.chain_symbol):
                continue
            base_fut: float = self.prev_underlying_prices.get(chain.chain_symbol) or 0.0
            if base_fut > 0 and chain.atm_impv:
                daily_fut: float = chain.atm_impv / (252 ** 0.5)
                for mult, _line, _tag in self.fut_sigma_lines:
                    self._fut_sigma_prices[mult] = base_fut * (1 + daily_fut * mult)
            break
        for mult, line, _tag in self.fut_sigma_lines:
            if line is None:
                continue
            if mult in self._fut_sigma_prices:
                line.setPos(self._fut_sigma_prices[mult])
                line.show()
            else:
                line.hide()
        self._place_fut_sigma_tags()

        for mult, line, label in self.iv_sigma_lines:
            sigma_level: float = mult * sigma_unit
            if sigma_unit > 0 and (
                abs(mult) == 0.5 or label_bottom <= sigma_level <= label_top
            ):
                line.setPos(sigma_level)
                line.show()
                # 段の名前とそのIVポイント（例: +0.5σ 1.12）
                label.setText(f"{mult:+.1f}σ {sigma_level:+.2f}")
                label.show()
            else:
                line.hide()
                label.hide()
        self._place_iv_sigma_labels()

        # 数字の重なりをほどくのは、縦軸が決まって描き終わってから。
        self._layout_impv_labels()

    def _place_fut_sigma_tags(self, *_args) -> None:
        """先物σ縦線の値段の札を、IVカーブの下のX軸（目盛りの数字の列）に置く。
        表示範囲の外の線は札も出さない。"""
        vb = self.impv_chart.getViewBox()
        (x0, x1), (y0, _y1) = vb.viewRange()
        for mult, _line, tag in self.fut_sigma_lines:
            price = self._fut_sigma_prices.get(mult)
            if price is None or not (x0 <= price <= x1):
                tag.hide()
                continue
            tag.setText(f"{price:,.0f}")
            # 横は線の位置、縦はX軸の下端（目盛りの数字の下の行）に揃える。
            local = self.impv_chart.mapFromScene(
                vb.mapViewToScene(QtCore.QPointF(price, y0))
            )
            axis_bottom: float = self.impv_chart.mapFromScene(
                self.impv_chart.getAxis("bottom").sceneBoundingRect().bottomLeft()
            ).y()
            tag.setPos(local.x(), axis_bottom - 1)
            tag.show()

    def _place_iv_sigma_labels(self, *_args) -> None:
        """前日比IVのσ帯の名前を、表示範囲の左端（左のY軸のすぐ右）に置く。"""
        vb = self.iv_diff_chart.getViewBox()
        (x0, x1), _ = vb.viewRange()
        width_px: float = vb.width()
        # 軸から 4px だけ離す（データ座標に直して足す）
        gap: float = (x1 - x0) / width_px * 4 if width_px > 0 else 0.0
        for _mult, line, label in self.iv_sigma_lines:
            label.setPos(x0 + gap, line.value())

    def update_curve_visible(self) -> None:
        """"""
        self._rebuild_legends()
        # 限月を隠すとその段が空くので、残りを詰め直す。表示/非表示を
        # 終えてから呼ぶ必要があるので、この関数の最後で呼んでいる。
        for chain_symbol, checkbox in self.chain_checks.items():
            call_mid_curve: pg.PlotCurveItem = self.call_mid_curves[chain_symbol]
            call_bid_curve: pg.PlotCurveItem = self.call_bid_curves[chain_symbol]
            call_ask_curve: pg.PlotCurveItem = self.call_ask_curves[chain_symbol]
            put_mid_curve: pg.PlotCurveItem = self.put_mid_curves[chain_symbol]
            put_bid_curve: pg.PlotCurveItem = self.put_bid_curves[chain_symbol]
            put_ask_curve: pg.PlotCurveItem = self.put_ask_curves[chain_symbol]
            # pricing_curve: pg.PlotCurveItem = self.pricing_curves[chain_symbol]
            prev_call_curve: pg.PlotCurveItem = self.prev_call_curves[chain_symbol]
            prev_put_curve: pg.PlotCurveItem = self.prev_put_curves[chain_symbol]
            p_line = self.eris_p_strike_lines[chain_symbol]
            c_line = self.eris_c_strike_lines[chain_symbol]
            d002_p_line = self.delta002_p_strike_lines[chain_symbol]
            d002_c_line = self.delta002_c_strike_lines[chain_symbol]
            atm_line = self.atm_strike_lines[chain_symbol]
            underlying_line = self.underlying_price_lines[chain_symbol]
            prev_underlying_line = self.prev_underlying_price_lines[chain_symbol]
            total_volume_bar = self.total_volume_bars[chain_symbol]
            oi_call_bar = self.oi_call_bars[chain_symbol]
            oi_put_bar = self.oi_put_bars[chain_symbol]
            volume_mode: str = self.volume_mode()
            iv_diff_pos_bar = self.iv_diff_pos_bars[chain_symbol]
            iv_diff_neg_bar = self.iv_diff_neg_bars[chain_symbol]
            level_bar = self.iv_level_bars[chain_symbol]
            slide_bar = self.iv_slide_bars[chain_symbol]
            level_curve = self.level_curves[chain_symbol]
            decomp: bool = self.decomp_check.isChecked()

            if checkbox.isChecked() and decomp:
                level_bar.show()
                slide_bar.show()
                level_curve.show()
            else:
                level_bar.hide()
                slide_bar.hide()
                level_curve.hide()

            if checkbox.isChecked():
                call_mid_curve.show()
                call_bid_curve.show()
                call_ask_curve.show()
                put_mid_curve.show()
                put_bid_curve.show()
                put_ask_curve.show()
                # pricing_curve.show()
                prev_call_curve.show()
                prev_put_curve.show()
                total_volume_bar.show()
                if decomp:
                    iv_diff_pos_bar.hide()
                    iv_diff_neg_bar.hide()
                else:
                    iv_diff_pos_bar.show()
                    iv_diff_neg_bar.show()
                # The labels are built for whichever mode is active, so they
                # simply follow the chain checkbox.
                for text_item in self.eris_neighbor_labels[chain_symbol]:
                    text_item.setVisible(True)
                for text_item in self.iv_diff_pos_text_items[chain_symbol]:
                    text_item.setVisible(True)
                for text_item in self.iv_diff_neg_text_items[chain_symbol]:
                    text_item.setVisible(True)
                for text_item in self.total_volume_text_items[chain_symbol]:
                    text_item.show()
                # 中段パネルは出来高か建玉かのどちらか。使わない方は隠す。
                total_volume_bar.setVisible(volume_mode == "volume")
                oi_call_bar.setVisible(volume_mode != "volume")
                oi_put_bar.setVisible(volume_mode != "volume")
            else:
                call_mid_curve.hide()
                call_bid_curve.hide()
                call_ask_curve.hide()
                put_mid_curve.hide()
                put_bid_curve.hide()
                put_ask_curve.hide()
                # pricing_curve.hide()
                prev_call_curve.hide()
                prev_put_curve.hide()
                p_line.hide()
                c_line.hide()
                d002_p_line.hide()
                d002_c_line.hide()

                atm_line.hide()
                underlying_line.hide()
                prev_underlying_line.hide()
                total_volume_bar.hide()
                oi_call_bar.hide()
                oi_put_bar.hide()
                iv_diff_pos_bar.hide()
                iv_diff_neg_bar.hide()
                for text_item in self.eris_neighbor_labels[chain_symbol]:
                    text_item.hide()
                for text_item in self.iv_diff_pos_text_items[chain_symbol]:
                    text_item.hide()
                for text_item in self.iv_diff_neg_text_items[chain_symbol]:
                    text_item.hide()
                for text_item in self.total_volume_text_items[chain_symbol]:
                    text_item.hide()

        self._layout_impv_labels()

    def _load_prev_day_futures_close(self, chain_symbol: str) -> float | None:
        """Load previous day's futures close price for a chain.

        chain_symbol is like "nk-202506.JPX"; futures symbol is "nk-202506".
        Reads pre_close directly from the most recent bar.
        """
        symbol: str = chain_symbol.split(".")[0]
        now: datetime = datetime.now(DB_TZ)
        database: BaseDatabase = get_database()

        # Only the newest bar is used, so ask for a short window first; the
        # wider one is the fallback for a market that has been closed a while.
        bars: list[BarData] = []
        for lookback in (timedelta(hours=2), timedelta(days=4)):
            bars = database.load_bar_data(
                symbol=symbol,
                exchange=Exchange.JPX,
                interval=Interval.MINUTE,
                start=now - lookback,
                end=now,
            )
            if bars:
                break
        if not bars:
            return None

        pre_close = bars[-1].pre_close
        return pre_close if pre_close else None

    def _on_impv_mouse_move(self, evt) -> None:
        """Show crosshair and coordinate label on impv_chart mouse hover."""
        pos = evt[0]
        if not self.impv_chart.sceneBoundingRect().contains(pos):
            self.impv_vline.hide()
            self.impv_hline.hide()
            self.impv_cursor_label.hide()
            return

        mouse_point = self.impv_chart.vb.mapSceneToView(pos)
        x: float = mouse_point.x()
        y: float = mouse_point.y()

        self.impv_vline.setPos(x)
        self.impv_hline.setPos(y)
        self.impv_vline.show()
        self.impv_hline.show()

        self.impv_cursor_label.setText(f"権利行使価格: {x:.0f}  IV: {y:.2f}%")
        self.impv_cursor_label.setPos(x, y)
        self.impv_cursor_label.show()


class ScenarioAnalysisChart(QtWidgets.QWidget):
    """"""

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        """"""
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.portfolio_name: str = portfolio_name

        self.init_ui()

    def init_ui(self) -> None:
        """"""
        self.setWindowTitle("情景分析")

        # Create widgets
        self.price_change_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.price_change_spin.setSuffix("%")
        self.price_change_spin.setMinimum(2)
        self.price_change_spin.setValue(10)

        self.impv_change_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.impv_change_spin.setSuffix("%")
        self.impv_change_spin.setMinimum(2)
        self.impv_change_spin.setValue(10)

        self.time_change_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.time_change_spin.setSuffix("日")
        self.time_change_spin.setMinimum(0)
        self.time_change_spin.setValue(1)

        self.target_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.target_combo.addItems([
            "盈亏",
            "Delta",
            "Gamma",
            "Theta",
            "Vega"
        ])

        button: QtWidgets.QPushButton = QtWidgets.QPushButton("执行分析")
        button.clicked.connect(self.run_analysis)

        # Create charts
        fig: Figure = Figure()
        canvas: FigureCanvas = FigureCanvas(fig)

        ax = fig.add_subplot(projection="3d")
        self.ax = cast(Axes3D, ax)
        self.ax.set_xlabel("价格涨跌 %")
        self.ax.set_ylabel("波动率涨跌 %")
        self.ax.set_zlabel("盈亏")

        # Set layout
        hbox1: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox1.addWidget(QtWidgets.QLabel("目标数据"))
        hbox1.addWidget(self.target_combo)
        hbox1.addWidget(QtWidgets.QLabel("时间衰减"))
        hbox1.addWidget(self.time_change_spin)
        hbox1.addStretch()

        hbox2: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox2.addWidget(QtWidgets.QLabel("价格变动"))
        hbox2.addWidget(self.price_change_spin)
        hbox2.addWidget(QtWidgets.QLabel("波动率变动"))
        hbox2.addWidget(self.impv_change_spin)
        hbox2.addStretch()
        hbox2.addWidget(button)

        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addLayout(hbox1)
        vbox.addLayout(hbox2)
        vbox.addWidget(canvas)

        self.setLayout(vbox)

    def run_analysis(self) -> None:
        """"""
        # Generate range
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        price_change_range = self.price_change_spin.value()
        price_changes = np.arange(-price_change_range, price_change_range + 1) / 100

        impv_change_range = self.impv_change_spin.value()
        impv_changes = np.arange(-impv_change_range, impv_change_range + 1) / 100

        time_change = self.time_change_spin.value() / ANNUAL_DAYS
        target_name = self.target_combo.currentText()

        # Check underlying price exists
        for underlying in portfolio.underlyings.values():
            if not underlying.mid_price:
                QtWidgets.QMessageBox.warning(
                    self,
                    "无法执行情景分析",
                    f"标的物{underlying.symbol}当前中间价为{underlying.mid_price}",
                    QtWidgets.QMessageBox.Ok
                )
                return

        # Run analysis calculation
        pnls: list = []
        deltas: list = []
        gammas: list = []
        thetas: list = []
        vegas: list = []

        for impv_change in impv_changes:
            pnl_buf: list = []
            delta_buf: list = []
            gamma_buf: list = []
            theta_buf: list = []
            vega_buf: list = []

            for price_change in price_changes:
                portfolio_pnl = 0
                portfolio_delta = 0.0
                portfolio_gamma = 0
                portfolio_theta = 0
                portfolio_vega = 0

                # Calculate underlying pnl
                for underlying in portfolio.underlyings.values():
                    if not underlying.net_pos:
                        continue

                    value = underlying.mid_price * underlying.net_pos * underlying.size
                    portfolio_pnl += value * price_change
                    portfolio_delta += value / 100

                # Calculate option pnl
                for option in portfolio.options.values():
                    if not option.net_pos:
                        continue

                    new_underlying_price = option.underlying.mid_price * (1 + price_change)
                    new_time_to_expiry = max(option.time_to_expiry - time_change, 0)
                    new_mid_impv = option.mid_impv * (1 + impv_change)

                    new_price, delta, gamma, theta, vega = option.calculate_greeks(
                        new_underlying_price,
                        option.strike_price,
                        option.interest_rate,
                        new_time_to_expiry,
                        new_mid_impv,
                        option.option_type
                    )

                    # 添加对option.tick为None的检查
                    if option.tick is None:
                        diff = 0
                    else:
                        diff = new_price - option.tick.last_price
                    multiplier = option.net_pos * option.size

                    portfolio_pnl += diff * multiplier
                    portfolio_delta += delta * multiplier
                    portfolio_gamma += gamma * multiplier
                    portfolio_theta += theta * multiplier
                    portfolio_vega += vega * multiplier

                pnl_buf.append(portfolio_pnl)
                delta_buf.append(portfolio_delta)
                gamma_buf.append(gamma_buf)
                theta_buf.append(theta_buf)
                vega_buf.append(vega_buf)

            pnls.append(pnl_buf)
            deltas.append(delta_buf)
            gammas.append(gamma_buf)
            thetas.append(theta_buf)
            vegas.append(vega_buf)

        # Plot chart
        if target_name == "盈亏":
            target_data: list = pnls
        elif target_name == "Delta":
            target_data = deltas
        elif target_name == "Gamma":
            target_data = gammas
        elif target_name == "Theta":
            target_data = thetas
        else:
            target_data = vegas

        self.update_chart(price_changes * 100, impv_changes * 100, target_data, target_name)

    def update_chart(
        self,
        price_changes: np.ndarray,
        impv_changes: np.ndarray,
        target_data: list[list[float]],
        target_name: str
    ) -> None:
        """"""
        self.ax.clear()

        price_changes, impv_changes = np.meshgrid(price_changes, impv_changes)

        self.ax.set_zlabel(target_name)
        self.ax.plot_surface(
            X=price_changes,
            Y=impv_changes,
            Z=np.array(target_data),
            rstride=1,
            cstride=1,
            cmap='coolwarm'
        )


def _load_option_bars_with_today(days: int) -> list[BarData]:
    """DAILYバー + 当日MINUTEフォールバックでオプションバーを取得する共通関数

    セッション構成:
      ナイトセッション 17:00～翌06:00 + デイセッション 08:45～15:40
      → 翌日15:45のdatetimeでDAILYバーとして保存される
    例: 4/7 17:00 ～ 4/8 15:40 のデータ → datetime=4/8 15:45 として保存
    """
    now: datetime = datetime.now(DB_TZ)
    start: datetime = now - timedelta(days=days)

    # 17:00以降はナイトセッション開始 = 翌営業日のデータ
    # DAILYバーは翌日15:45で保存されるため、endを翌日末まで拡張
    if now.hour >= 17:
        session_date: datetime = (now + timedelta(days=1))
    else:
        session_date = now
    end: datetime = session_date.replace(hour=23, minute=59, second=59, microsecond=0)

    database: BaseDatabase = get_database()
    daily_bars: list[BarData] = database.load_option_data(
        symbol="",
        exchange=Exchange.JPX,
        interval=Interval.DAILY,
        start=start,
        end=end,
    )

    # 現在のセッション日のDAILYバーがあるか確認
    session_date_str: str = session_date.strftime("%Y-%m-%d")
    has_session_data: bool = any(
        bar.datetime.strftime("%Y-%m-%d") == session_date_str for bar in daily_bars
    )

    if not has_session_data:
        # ナイトセッション開始（当日or前日17:00）からのMINUTEバーを取得
        if now.hour >= 17:
            minute_start: datetime = now.replace(
                hour=17, minute=0, second=0, microsecond=0
            )
        else:
            minute_start = (now - timedelta(days=1)).replace(
                hour=17, minute=0, second=0, microsecond=0
            )
        minute_bars: list[BarData] = database.load_option_data(
            symbol="",
            exchange=Exchange.JPX,
            interval=Interval.MINUTE,
            start=minute_start,
            end=now,
        )

        if minute_bars:
            latest_by_symbol: dict[str, BarData] = {}
            for bar in minute_bars:
                existing = latest_by_symbol.get(bar.symbol)
                if existing is None or bar.datetime > existing.datetime:
                    latest_by_symbol[bar.symbol] = bar

            # セッション日の15:45として統一
            session_dt: datetime = session_date.replace(
                hour=15, minute=45, second=0, microsecond=0
            )
            for bar in latest_by_symbol.values():
                bar.datetime = session_dt
                bar.interval = Interval.DAILY
                daily_bars.append(bar)

    return daily_bars


def _bucket_floor(dt: datetime, minutes: int) -> datetime:
    """Floor a datetime to the start of its `minutes`-minute bucket.

    60分未満（30m）は時の中で分を切り捨て、60分以上は N 時間で切り捨てる。"""
    if minutes < 60:
        return dt.replace(
            minute=dt.minute - dt.minute % minutes, second=0, microsecond=0
        )
    hours: int = minutes // 60
    return dt.replace(
        hour=dt.hour - dt.hour % hours, minute=0, second=0, microsecond=0
    )


def _extract_month(bar: BarData) -> str:
    """シンボル(例: nk-2604-C-35000)から限月部分を抽出"""
    parts: list[str] = bar.symbol.split("-")
    return parts[1] if len(parts) >= 2 else ""


def _filter_bars_by_month(bars: list[BarData], month: str) -> list[BarData]:
    """限月でバーをフィルタ。'全て'の場合はフィルタなし"""
    if month == "全て":
        return bars
    return [b for b in bars if _extract_month(b) == month]


def _populate_month_combo(combo: QtWidgets.QComboBox, bars: list[BarData]) -> None:
    """バーから限月一覧を取得してコンボボックスに設定"""
    prev_text: str = combo.currentText()
    months: set[str] = set()
    for bar in bars:
        m: str = _extract_month(bar)
        if m:
            months.add(m)
    combo.clear()
    combo.addItem("全て")
    for m in sorted(months):
        combo.addItem(m)
    # 以前の選択を復元
    idx: int = combo.findText(prev_text)
    if idx >= 0:
        combo.setCurrentIndex(idx)


def _interpolate_iv_at_delta(
    day_bars: list[BarData], target_delta: float
) -> float | None:
    """
    Linearly interpolate IV at exactly target_delta.

    Picks the two same-side option bars (puts for negative target, calls for positive)
    whose deltas bracket target_delta, then interpolates IV between them.
    Returns the IV as a fraction (multiply by 100 for percent) or None when the
    target cannot be bracketed (no extrapolation outside the chain).
    """
    if target_delta < 0:
        side_bars: list[BarData] = [b for b in day_bars if b.delta < 0]
    elif target_delta > 0:
        side_bars = [b for b in day_bars if b.delta > 0]
    else:
        return None

    if not side_bars:
        return None

    side_bars.sort(key=lambda b: b.delta)

    lo_bar: BarData | None = None
    hi_bar: BarData | None = None
    for bar in side_bars:
        if bar.delta <= target_delta:
            lo_bar = bar
        if bar.delta >= target_delta:
            hi_bar = bar
            break

    # Don't extrapolate when target is outside the available delta range.
    if lo_bar is None or hi_bar is None:
        return None

    if lo_bar is hi_bar or hi_bar.delta == lo_bar.delta:
        return lo_bar.iv

    t: float = (target_delta - lo_bar.delta) / (hi_bar.delta - lo_bar.delta)
    return lo_bar.iv + t * (hi_bar.iv - lo_bar.iv)


class IVDecayChart(QtWidgets.QWidget):
    """IV実績vs理論減衰チャート - イベント後のIV残像を定量化"""

    SETTING_FILENAME: str = "iv_decay_chart_setting.json"

    DELTA_TARGETS: list[tuple[str, float, str]] = [
        ("ATM (Δ0.50)", -0.50, "#ffffff"),
        ("Put Δ0.10", -0.10, "#ff8800"),
        ("Call Δ0.10", 0.10, "#00ccff"),
    ]

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.portfolio_name: str = portfolio_name
        self.fig: Figure = Figure(figsize=(12, 6))
        self.canvas: FigureCanvas = FigureCanvas(self.fig)

        # Cursor state
        self._cursor_vline = None
        self._cursor_annot = None
        self._cursor_date_labels: list[str] = []
        self._cursor_actual_ivs: list[float] = []
        self._cursor_theory_ivs: list[float] = []
        self._cursor_ax = None
        self._cursor_cid = None

        self.init_ui()
        self._load_settings()

    def _save_settings(self) -> None:
        data: dict = {
            "window_width": self.width(),
            "window_height": self.height(),
        }
        save_json(self.SETTING_FILENAME, data)

    def _load_settings(self) -> None:
        data: dict = load_json(self.SETTING_FILENAME)
        if not data:
            return
        win_w: int = data.get("window_width", 0)
        win_h: int = data.get("window_height", 0)
        if win_w > 0 and win_h > 0:
            self.resize(win_w, win_h)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._save_settings()
        super().closeEvent(event)

    def init_ui(self) -> None:
        self.setWindowTitle("IV実績 vs 理論減衰")
        self.resize(1000, 600)

        self.days_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.days_spin.setMinimum(5)
        self.days_spin.setMaximum(90)
        self.days_spin.setValue(45)
        self.days_spin.setSuffix("日")

        self.event_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.event_combo.setFixedWidth(220)

        self.month_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.month_combo.setFixedWidth(100)

        self.delta_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for label, _delta, _color in self.DELTA_TARGETS:
            self.delta_combo.addItem(label)

        self.after_days_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.after_days_spin.setMinimum(3)
        self.after_days_spin.setMaximum(30)
        self.after_days_spin.setValue(30)
        self.after_days_spin.setSuffix("日後")

        scan_button: QtWidgets.QPushButton = QtWidgets.QPushButton("イベント検出")
        scan_button.clicked.connect(self.scan_events)

        plot_button: QtWidgets.QPushButton = QtWidgets.QPushButton("描画")
        plot_button.clicked.connect(self.run_analysis)

        hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox.addWidget(QtWidgets.QLabel("期間"))
        hbox.addWidget(self.days_spin)
        hbox.addWidget(QtWidgets.QLabel("限月"))
        hbox.addWidget(self.month_combo)
        hbox.addWidget(scan_button)
        hbox.addWidget(QtWidgets.QLabel("イベント日"))
        hbox.addWidget(self.event_combo)
        hbox.addWidget(QtWidgets.QLabel("デルタ"))
        hbox.addWidget(self.delta_combo)
        hbox.addWidget(QtWidgets.QLabel("表示"))
        hbox.addWidget(self.after_days_spin)
        hbox.addStretch()
        hbox.addWidget(plot_button)

        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addWidget(self.canvas)
        self.setLayout(vbox)

    def _build_daily_iv(
        self, bars: list[BarData], target_delta: float, month: str = "全て"
    ) -> dict[str, float]:
        """日付→IV(%) の辞書を構築"""
        filtered: list[BarData] = _filter_bars_by_month(bars, month)

        date_bars: dict[str, list[BarData]] = {}
        for bar in filtered:
            if bar.iv <= 0 or bar.delta == 0:
                continue
            date_key: str = bar.datetime.strftime("%Y-%m-%d")
            date_bars.setdefault(date_key, []).append(bar)

        daily_iv: dict[str, float] = {}
        for date_key in sorted(date_bars.keys()):
            best_bar: BarData | None = None
            best_diff: float = float("inf")
            for bar in date_bars[date_key]:
                diff: float = abs(bar.delta - target_delta)
                if diff < best_diff:
                    best_diff = diff
                    best_bar = bar
            if best_bar and best_diff < 0.05:
                daily_iv[date_key] = best_bar.iv * 100
        return daily_iv

    def scan_events(self) -> None:
        """IVスパイク（前日比が大きい日）を自動検出してcomboに追加"""
        days: int = self.days_spin.value()
        bars: list[BarData] = _load_option_bars_with_today(days)
        if not bars:
            return

        _populate_month_combo(self.month_combo, bars)
        month: str = self.month_combo.currentText()

        # ATMのIV時系列を構築
        daily_iv: dict[str, float] = self._build_daily_iv(bars, -0.50, month)
        sorted_dates: list[str] = sorted(daily_iv.keys())
        if len(sorted_dates) < 3:
            return

        # 前日比を計算してスパイクを検出
        spikes: list[tuple[str, float]] = []
        for i in range(1, len(sorted_dates)):
            prev_iv: float = daily_iv[sorted_dates[i - 1]]
            curr_iv: float = daily_iv[sorted_dates[i]]
            change: float = curr_iv - prev_iv
            if change > 0:
                spikes.append((sorted_dates[i], change))

        # 変化量の大きい順にソート
        spikes.sort(key=lambda x: x[1], reverse=True)

        self.event_combo.clear()
        for date_key, change in spikes[:15]:
            self.event_combo.addItem(f"{date_key} (+{change:.1f}%)")

    def run_analysis(self) -> None:
        event_text: str = self.event_combo.currentText()
        if not event_text:
            QtWidgets.QMessageBox.warning(
                self, "未選択", "先に「イベント検出」でイベント日を選択してください",
                QtWidgets.QMessageBox.Ok,
            )
            return

        event_date: str = event_text[:10]
        delta_idx: int = self.delta_combo.currentIndex()
        _label, target_delta, color = self.DELTA_TARGETS[delta_idx]
        month: str = self.month_combo.currentText()

        days: int = self.days_spin.value()
        bars: list[BarData] = _load_option_bars_with_today(days)
        if not bars:
            return

        daily_iv: dict[str, float] = self._build_daily_iv(bars, target_delta, month)
        sorted_dates: list[str] = sorted(daily_iv.keys())

        if event_date not in sorted_dates:
            return

        event_idx: int = sorted_dates.index(event_date)
        after_days: int = self.after_days_spin.value()
        # イベント前1日 + イベント日 + after_days
        start_idx: int = max(0, event_idx - 1)
        end_idx: int = min(len(sorted_dates), event_idx + after_days + 1)

        plot_dates: list[str] = sorted_dates[start_idx:end_idx]
        actual_ivs: list[float] = [daily_iv.get(d, float("nan")) for d in plot_dates]

        # イベント日のIVをピークとして理論減衰カーブ（√t）を計算
        peak_iv: float = daily_iv[event_date]
        # イベント前日のIVをベースラインとする
        if event_idx > 0:
            base_iv: float = daily_iv.get(sorted_dates[event_idx - 1], peak_iv * 0.8)
        else:
            base_iv = peak_iv * 0.8
        iv_spike: float = peak_iv - base_iv

        event_pos: int = event_idx - start_idx
        theory_ivs: list[float] = []
        for k in range(len(plot_dates)):
            t: int = k - event_pos  # イベント日からの日数
            if t < 0:
                theory_ivs.append(float("nan"))
            elif t == 0:
                theory_ivs.append(peak_iv)
            else:
                # 理論減衰: spike / √(t+1) + base
                decay: float = iv_spike / np.sqrt(t + 1)
                theory_ivs.append(base_iv + decay)

        self.update_chart(plot_dates, actual_ivs, theory_ivs, event_date, event_pos, _label, color)

    def update_chart(
        self,
        date_labels: list[str],
        actual_ivs: list[float],
        theory_ivs: list[float],
        event_date: str,
        event_pos: int,
        delta_label: str,
        color: str,
    ) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        x = np.arange(len(date_labels))

        # 実績IV
        ax.plot(x, actual_ivs, color=color, linewidth=2, label=f"実績IV ({delta_label})",
                marker="o", markersize=5)

        # 各線分の中心に前日比テキストを表示
        for i in range(1, len(actual_ivs)):
            prev_val: float = actual_ivs[i - 1]
            curr_val: float = actual_ivs[i]
            if np.isnan(prev_val) or np.isnan(curr_val):
                continue
            diff_val: float = curr_val - prev_val
            mid_x: float = (x[i - 1] + x[i]) / 2
            mid_y: float = (prev_val + curr_val) / 2
            text_color: str = "#ff6666" if diff_val >= 0 else "#00ff99"
            ax.text(
                mid_x, mid_y, f"{diff_val:+.1f}",
                ha="center", va="bottom", fontsize=11,
                color=text_color, fontweight="bold",
            )

        # 理論減衰カーブ
        ax.plot(x, theory_ivs, color="#888888", linewidth=1.5, linestyle="--",
                label="理論減衰 (1/√t)", marker="", markersize=0)

        # 残像領域を塗りつぶし（実績が理論より高い部分）
        actual_arr = np.array(actual_ivs, dtype=float)
        theory_arr = np.array(theory_ivs, dtype=float)
        mask = ~(np.isnan(actual_arr) | np.isnan(theory_arr))
        if mask.any():
            ax.fill_between(
                x, actual_arr, theory_arr,
                where=mask & (actual_arr > theory_arr),
                alpha=0.3, color="#ff6666", label="IV残像",
            )

        # イベント日の縦線
        ax.axvline(x=event_pos, color="#ffff00", linewidth=1, linestyle=":", alpha=0.7)
        ax.text(event_pos, ax.get_ylim()[1], f" Event\n {event_date}",
                color="#ffff00", fontsize=8, va="top")

        ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
        ax.grid(True, alpha=0.3)

        # X軸ラベル
        relative_labels: list[str] = []
        for i, d in enumerate(date_labels):
            offset: int = i - event_pos
            if offset == 0:
                relative_labels.append(f"E\n{d[5:]}")
            elif offset < 0:
                relative_labels.append(f"{offset}\n{d[5:]}")
            else:
                relative_labels.append(f"+{offset}\n{d[5:]}")

        ax.set_xticks(x)
        ax.set_xticklabels(relative_labels, fontsize=7, ha="center")

        ax.set_title(f"IV実績 vs 理論減衰 — {delta_label}", fontsize=12)
        ax.set_xlabel("イベント日からの日数")
        ax.set_ylabel("IV (年率%)")

        # Setup cursor
        self._cursor_ax = ax
        self._cursor_date_labels = date_labels
        self._cursor_actual_ivs = actual_ivs
        self._cursor_theory_ivs = theory_ivs

        self._cursor_vline = ax.axvline(x=0, color="#ffffff", linewidth=0.5, linestyle="--", alpha=0.5, visible=False)
        self._cursor_annot = ax.annotate(
            "", xy=(0, 0), xytext=(15, 15),
            textcoords="offset points",
            fontsize=8,
            color="#ffffff",
            bbox=dict(boxstyle="round,pad=0.3", fc="#333333", ec="#888888", alpha=0.9),
        )
        self._cursor_annot.set_visible(False)

        if self._cursor_cid:
            self.canvas.mpl_disconnect(self._cursor_cid)
        self._cursor_cid = self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        self.fig.tight_layout()
        self.canvas.draw()

    def _on_mouse_move(self, event) -> None:
        if event.inaxes is None or self._cursor_ax is None:
            if self._cursor_vline:
                self._cursor_vline.set_visible(False)
            if self._cursor_annot:
                self._cursor_annot.set_visible(False)
            self.canvas.draw_idle()
            return

        ix: int = int(round(event.xdata))
        if ix < 0 or ix >= len(self._cursor_date_labels):
            self._cursor_vline.set_visible(False)
            self._cursor_annot.set_visible(False)
            self.canvas.draw_idle()
            return

        self._cursor_vline.set_xdata([ix])
        self._cursor_vline.set_visible(True)

        date_str: str = self._cursor_date_labels[ix]
        lines: list[str] = [date_str]

        if ix < len(self._cursor_actual_ivs) and not np.isnan(self._cursor_actual_ivs[ix]):
            lines.append(f"実績IV: {self._cursor_actual_ivs[ix]:.1f}%")
        if ix < len(self._cursor_theory_ivs) and not np.isnan(self._cursor_theory_ivs[ix]):
            lines.append(f"理論IV: {self._cursor_theory_ivs[ix]:.1f}%")

        self._cursor_annot.set_text("\n".join(lines))
        self._cursor_annot.xy = (ix, event.ydata)
        self._cursor_annot.set_visible(True)

        self.canvas.draw_idle()


class IVTimeSeriesChart(QtWidgets.QWidget):
    """IV時系列チャート - デルタレベル別IV推移の折れ線グラフ"""

    SETTING_FILENAME: str = "iv_timeseries_chart_setting.json"
    VI_COLOR: str = "#ff4081"     # 日経VI（ピンク）
    VI_M1_COLOR: str = "#ffb0ff"  # VI 1限月（IV推移と同じ薄いピンク）
    # 線上の差分ラベルは |差分| がこの値以上のときだけ出す（小さい動きは省く）
    DIFF_LABEL_MIN: float = 0.5
    # 先物の価格軸を IV の右目盛りの外へずらす量（pt）
    # （IV目盛りの列に IV の札＋最後の差分を出すので、その幅ぶん）
    FUT_AXIS_OFFSET_PT: float = 64.0

    DELTA_TARGETS: list[tuple[str, float, str]] = [
        ("ATM (Δ0.50)", -0.50, "#ffffff"),
        ("Put Δ0.10", -0.10, "#00ccff"),
        ("Call Δ0.10", 0.10, "#ff8800"),
    ]

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.portfolio_name: str = portfolio_name
        self.fig: Figure = Figure(figsize=(12, 6))
        self.canvas: FigureCanvas = FigureCanvas(self.fig)

        # Cursor state
        self._cursor_vline = None
        self._cursor_text = None
        self._cursor_date_labels: list[str] = []
        self._cursor_series: dict[str, list[float]] = {}
        self._cursor_futures_values: list[float] = []
        self._cursor_plot_targets: list[tuple[str, float, str]] = []
        self._cursor_ax = None
        self._cursor_cid = None

        # Incremental refresh caches (see _load_daily_option_bars). A full
        # refresh re-reads every bar in 期間; 自動更新 keeps what it already
        # aggregated and re-reads only the newest bars.
        self._daily_key: int | None = None
        self._daily_bars: dict[str, dict[str, BarData]] = {}
        self._fallback_bars: dict[str, BarData] = {}
        self._fallback_dt: datetime | None = None
        self._daily_dt: datetime | None = None
        self._fut_key: tuple | None = None
        self._fut_buckets: dict[str, dict] = {}
        self._pin_key: tuple | None = None
        self._pin_buckets: dict[str, dict[str, BarData]] = {}
        self._pin_dt: datetime | None = None
        self._ohlc_key: tuple | None = None
        self._ohlc: dict[str, tuple[float, float, float, float]] = {}
        self._ohlc_dt: datetime | None = None
        # 日経VI（先物分足の n225_vi、%単位）のセッション日ごとの最後の値。
        self._daily_vi: dict[str, float] = {}
        self._daily_vi_m1: dict[str, float] = {}    # 同じく n225_vi_m1
        # 先物の前日終値（読んだ分足のうち一番新しいものの pre_close）。
        self._fut_pre_close: float = 0.0

        self.init_ui()
        self._load_settings()

    def _save_settings(self) -> None:
        data: dict = {
            "window_width": self.width(),
            "window_height": self.height(),
            "show_decay": self.decay_check.isChecked(),
            "show_pinned_decay": self.pinned_decay_check.isChecked(),
            "show_vi_decay": self.vi_decay_check.isChecked(),
            "show_level_decay": self.level_decay_check.isChecked(),
            "show_envelope": self.envelope_check.isChecked(),
            "show_skew": self.skew_check.isChecked(),
            "show_level": self.level_check.isChecked(),
            "show_vi": self.vi_check.isChecked(),
            "show_vi_m1": self.vi_m1_check.isChecked(),
            "show_pinned": self.pinned_check.isChecked(),
            "show_delta_lines": self.delta_lines_check.isChecked(),
            "show_atm": self.atm_check.isChecked(),
            "show_futures": self.futures_check.isChecked(),
            "show_current_price": self.current_price_check.isChecked(),
            "show_fut_sigma": self.fut_sigma_check.isChecked(),
            "interval": self.interval_combo.currentText(),
            "auto_refresh": self.auto_refresh_check.isChecked(),
            "refresh_interval": self.refresh_interval_spin.value(),
        }
        save_json(self.SETTING_FILENAME, data)

    def _load_settings(self) -> None:
        data: dict = load_json(self.SETTING_FILENAME)
        if not data:
            return
        win_w: int = data.get("window_width", 0)
        win_h: int = data.get("window_height", 0)
        if win_w > 0 and win_h > 0:
            self.resize(win_w, win_h)
        # 読み込み中はチェックボックスの toggled → run_analysis を止める。
        # 起動途中（まだ非表示）で描き直すと、データが無いときの警告
        # ダイアログが開いて止まる。最初の描画は showEvent に任せる。
        checks: list[tuple[QtWidgets.QCheckBox, str, bool]] = [
            (self.decay_check, "show_decay", True),
            (self.pinned_decay_check, "show_pinned_decay", True),
            (self.vi_decay_check, "show_vi_decay", True),
            (self.level_decay_check, "show_level_decay", True),
            (self.envelope_check, "show_envelope", True),
            (self.skew_check, "show_skew", False),
            (self.level_check, "show_level", False),
            (self.vi_check, "show_vi", True),
            (self.vi_m1_check, "show_vi_m1", True),
            (self.pinned_check, "show_pinned", True),
            (self.delta_lines_check, "show_delta_lines", False),
            (self.atm_check, "show_atm", False),
            (self.futures_check, "show_futures", True),
            (self.current_price_check, "show_current_price", True),
            (self.fut_sigma_check, "show_fut_sigma", True),
        ]
        for box, key, default in checks:
            box.blockSignals(True)
            box.setChecked(data.get(key, default))
            box.blockSignals(False)
        self.interval_combo.setCurrentText(data.get("interval", "1H"))
        self.refresh_interval_spin.setValue(data.get("refresh_interval", 1))
        # Setting this checked starts the timer via _on_auto_refresh_toggled.
        self.auto_refresh_check.setChecked(data.get("auto_refresh", True))

    def _on_auto_refresh_toggled(self, checked: bool) -> None:
        """Start/stop the auto-refresh timer when the checkbox is toggled.

        When turned on while the window is visible, refresh immediately so the
        chart (and 最終更新 stamp) update right away instead of waiting a full
        interval. (During startup the widget is hidden, so we only arm the
        timer — the visibility gate in _auto_refresh handles the rest.)"""
        if checked:
            self._refresh_timer.start(self.refresh_interval_spin.value() * 60 * 1000)
            if self.isVisible():
                self.run_analysis(show_warnings=False, incremental=True)
        else:
            self._refresh_timer.stop()

    def _auto_refresh(self) -> None:
        """Timer slot: refresh silently, and only while the window is open.

        The widget is constructed (hidden) at OptionMaster start, so the
        restored 自動更新 setting can start the timer before the chart is ever
        opened. Skip when not visible, and never pop modal warnings for a
        background refresh (e.g. month = 全て with an intraday 時間足).

        incremental=True so the tick only reads the bars recorded since the
        previous refresh instead of re-reading (and re-aggregating) all of
        期間 on the GUI thread. 更新 stays a full reload."""
        if not self.isVisible():
            return
        self.run_analysis(show_warnings=False, incremental=True)

    def _on_refresh_interval_changed(self, minutes: int) -> None:
        """Apply a new interval immediately if auto-refresh is active."""
        if self.auto_refresh_check.isChecked():
            self._refresh_timer.start(minutes * 60 * 1000)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """The window instance is reused (the menu button just calls .show()),
        and closeEvent stops the refresh timer — so restart it here whenever the
        window is (re)opened while 自動更新 is on, and refresh immediately so it
        isn't left showing a stale 最終更新 time."""
        super().showEvent(event)
        if self.auto_refresh_check.isChecked():
            self._refresh_timer.start(self.refresh_interval_spin.value() * 60 * 1000)
            self.run_analysis(show_warnings=False, incremental=True)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._refresh_timer.stop()
        self._save_settings()
        super().closeEvent(event)

    def init_ui(self) -> None:
        self.setWindowTitle("IV時系列チャート")
        self.resize(1000, 600)

        self.days_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.days_spin.setMinimum(3)
        self.days_spin.setMaximum(90)
        self.days_spin.setValue(21)
        self.days_spin.setSuffix("日")

        self.month_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.month_combo.setFixedWidth(100)

        # 時間足: 1D uses per-strike option chain (current behaviour); intraday
        # intervals resample the futures minute-bar IV (ATM / eris Δ0.1).
        self.interval_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.interval_combo.addItems(["30m", "1H", "2H", "4H", "8H", "12H", "1D"])
        self.interval_combo.setCurrentText("1H")

        self.delta_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.delta_combo.addItem("全デルタ")
        for label, _delta, _color in self.DELTA_TARGETS:
            self.delta_combo.addItem(label)

        # IV理論減衰（直近のピークから 1/√t）。デルタ線（＋日経VI）用と
        # ピン留め線用を別々に切り替える。
        self.decay_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("デルタ線 減衰")
        self.decay_check.setChecked(True)
        self.decay_check.setToolTip(
            "Put Δ0.10 / ATM / Call Δ0.10 のIV理論減衰（破線）"
        )
        self.decay_check.toggled.connect(self.run_analysis)
        self.vi_decay_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日経VI 減衰")
        self.vi_decay_check.setChecked(True)
        self.vi_decay_check.setToolTip(
            "日経VI・VI 1限月 のIV理論減衰（破線）。表示しているVIの線にだけ出ます。"
        )
        self.vi_decay_check.toggled.connect(self.run_analysis)
        self.level_decay_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("面の上下 減衰")
        self.level_decay_check.setChecked(True)
        self.level_decay_check.setToolTip(
            "ATM 面の上下 のIV理論減衰（黄色の点線）。面の上下を表示しているときだけ出ます。"
        )
        self.level_decay_check.toggled.connect(self.run_analysis)
        self.pinned_decay_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("ピン留め 減衰")
        self.pinned_decay_check.setChecked(True)
        self.pinned_decay_check.setToolTip(
            "ピン留め線（固定行使価格）のIV理論減衰（点線）。\n"
            "ピン留め線を表示しているときだけ出ます。"
        )
        self.pinned_decay_check.toggled.connect(self.run_analysis)
        self.envelope_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("残像")
        self.envelope_check.setChecked(True)
        self.skew_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("スキュー")
        self.pinned_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("ピン留め(固定行使価格)")
        self.pinned_check.setChecked(True)

        # デルタ線（Put Δ0.10 / ATM / Call Δ0.10）の表示/非表示。
        # ピン留め線とほぼ重なるので、ピン留めだけ見たいときに消せる。
        self.delta_lines_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("デルタ線")
        self.delta_lines_check.setChecked(False)
        self.delta_lines_check.setToolTip(
            "Put Δ0.10 / ATM / Call Δ0.10 のIV線（前日比・残像・理論減衰を含む）の表示/非表示"
        )
        self.delta_lines_check.toggled.connect(self.run_analysis)

        # ATM のデルタ線とピン留め線（残像・理論減衰・差分を含む）の表示/非表示。
        # Put / Call だけ見たいときに ATM の2本をまとめて消せる。
        self.atm_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("ATM")
        self.atm_check.setChecked(False)
        self.atm_check.setToolTip(
            "ATM (Δ0.50) のデルタ線とピン留め線（残像・理論減衰・差分を含む）の表示/非表示"
        )
        self.atm_check.toggled.connect(self.run_analysis)

        # ATM の面の上下だけのIV: 今日のIVを前日と同じモネネスで測り直した水準。
        # 通常のATM線との差が「滑り」なので、2本並べるとボラそのものが買われて
        # いるのか、先物が動いてスマイル上を滑っただけなのかが分かる。
        self.level_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("面の上下")
        self.level_check.setChecked(False)
        self.level_check.setToolTip(
            "ATMの面の上下だけのIV（前日と同じモネネスで測り直した今日のIV）。\n"
            "ATM線より上なら、先物の動きを除いてもボラが買われています。"
        )
        self.level_check.toggled.connect(self.run_analysis)

        # 日経VI: 先物分足に記録された n225_vi（楽天RSSアドインの NVI-E）。
        self.vi_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日経VI")
        self.vi_check.setChecked(True)
        self.vi_check.setToolTip(
            "先物分足に記録された日経VI（n225_vi、楽天RSSアドインの NVI-E）。\n"
            "時間足ではその足の最後の値、1D ではセッションの最後の値。"
        )
        self.vi_check.toggled.connect(self.run_analysis)

        # 1限月だけで計算したVI。残存が短いと日経VI(30日)は1限月をほとんど含まない。
        self.vi_m1_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("VI 1限月")
        self.vi_m1_check.setChecked(True)
        self.vi_m1_check.setToolTip(
            "1限月のオプションだけで計算したVI（先物分足の n225_vi_m1）。\n"
            "値の取り方は日経VI と同じ。SQが近いと残存が短いぶん大きくなり、\n"
            "限月が替わる所で値が飛びます。"
        )
        self.vi_m1_check.toggled.connect(self.run_analysis)

        # 先物（ローソク足／終値線と右の価格軸）の表示・非表示。
        # OFF のときは先物の現在値・前日終値・σ線も一緒に消える。
        self.futures_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("先物")
        self.futures_check.setChecked(True)
        self.futures_check.setToolTip(
            "先物のローソク足と右の価格軸を表示。\n"
            "OFF にすると先物の現在値・前日終値・σ線も表示しない"
        )
        self.futures_check.toggled.connect(self.run_analysis)

        # Futures current-value line + right-edge price tag (like 株価チャット).
        self.current_price_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("現在値")
        self.current_price_check.setChecked(True)
        self.current_price_check.setToolTip("先物の現在値に水平線と価格ラベルを表示")
        self.current_price_check.toggled.connect(self.run_analysis)

        # 先物σの横線（点数図と同じ: 前日終値 × (1 ± ATM日率IV × n)）
        self.fut_sigma_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("先物σ")
        self.fut_sigma_check.setChecked(True)
        self.fut_sigma_check.setToolTip(
            "先物の ±0.5σ, ±1.0σ … の横線（点数図と同じ）。\n"
            "σ = 前日終値 × ATM IV / √252。先物の軸に収まる段だけ描く"
        )
        self.fut_sigma_check.toggled.connect(self.run_analysis)

        # Auto-refresh: interval (minutes) + enable checkbox, before 更新 button
        self.refresh_interval_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.refresh_interval_spin.setMinimum(1)
        self.refresh_interval_spin.setMaximum(120)
        self.refresh_interval_spin.setValue(1)
        self.refresh_interval_spin.setSuffix("分")
        self.refresh_interval_spin.setFixedWidth(60)
        self.refresh_interval_spin.setToolTip("自動更新の間隔（分）")
        self.auto_refresh_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("自動更新")

        self._refresh_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._refresh_timer.timeout.connect(self._auto_refresh)
        self.auto_refresh_check.toggled.connect(self._on_auto_refresh_toggled)
        self.refresh_interval_spin.valueChanged.connect(self._on_refresh_interval_changed)
        # 既定は ON。connect の後に入れてタイマーも起こす（まだ非表示なので
        # すぐの再描画は走らない）。
        self.auto_refresh_check.setChecked(True)

        # Timestamp of the last refresh (manual or auto), to confirm updates
        self.last_update_label: QtWidgets.QLabel = QtWidgets.QLabel("最終更新: ---")

        button: QtWidgets.QPushButton = QtWidgets.QPushButton("更新")
        button.clicked.connect(self.run_analysis)

        hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox.addWidget(QtWidgets.QLabel("期間"))
        hbox.addWidget(self.days_spin)
        hbox.addWidget(QtWidgets.QLabel("限月"))
        hbox.addWidget(self.month_combo)
        hbox.addWidget(QtWidgets.QLabel("時間足"))
        hbox.addWidget(self.interval_combo)
        hbox.addWidget(QtWidgets.QLabel("デルタ"))
        hbox.addWidget(self.delta_combo)
        hbox.addStretch()
        hbox.addWidget(self.decay_check)
        hbox.addWidget(self.pinned_decay_check)
        hbox.addWidget(self.vi_decay_check)
        hbox.addWidget(self.level_decay_check)
        hbox.addWidget(self.envelope_check)
        hbox.addWidget(self.skew_check)
        hbox.addWidget(self.atm_check)
        hbox.addWidget(self.delta_lines_check)
        hbox.addWidget(self.pinned_check)
        hbox.addWidget(self.level_check)
        hbox.addWidget(self.vi_check)
        hbox.addWidget(self.vi_m1_check)
        hbox.addWidget(self.futures_check)
        hbox.addWidget(self.current_price_check)
        hbox.addWidget(self.fut_sigma_check)
        hbox.addWidget(self.refresh_interval_spin)
        hbox.addWidget(self.auto_refresh_check)
        hbox.addWidget(button)
        hbox.addWidget(self.last_update_label)

        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        # ウィンドウの左右に余白を作らない（チャートを端まで使う）
        vbox.setContentsMargins(0, 2, 0, 0)
        vbox.setSpacing(2)
        hbox.setContentsMargins(6, 0, 6, 0)
        vbox.addLayout(hbox)
        # stretch=1 so the canvas takes all extra vertical space and the
        # toolbar row stays at its natural (minimal) height.
        vbox.addWidget(self.canvas, 1)
        self.setLayout(vbox)

    def build_series(
        self, bars: list[BarData]
    ) -> tuple[list[str], dict[str, list[float]]]:
        """個別オプションバーからデルタレベル別IV時系列を構築 (delta-interpolated)."""
        date_bars: dict[str, list[BarData]] = {}
        for bar in bars:
            if bar.iv <= 0 or bar.delta == 0:
                continue
            date_key: str = bar.datetime.strftime("%Y-%m-%d")
            date_bars.setdefault(date_key, []).append(bar)

        sorted_dates: list[str] = sorted(date_bars.keys())
        if not sorted_dates:
            return [], {}

        series: dict[str, list[float]] = {}
        for label, target_delta, _color in self.DELTA_TARGETS:
            series[label] = []

        for date_key in sorted_dates:
            day_bars: list[BarData] = date_bars[date_key]

            for label, target_delta, _color in self.DELTA_TARGETS:
                iv: float | None = _interpolate_iv_at_delta(day_bars, target_delta)
                if iv is not None and iv > 0:
                    series[label].append(iv * 100)
                else:
                    series[label].append(float("nan"))

        return sorted_dates, series

    def build_strike_anchored_series(
        self, bars: list[BarData], date_labels: list[str]
    ) -> tuple[dict[str, list[float]], dict[str, str]]:
        """Pin one option contract per Δ-target on the latest date and follow its IV.

        For each delta target, the contract whose delta is closest to the target
        on the most-recent valid date is selected ("anchor"). Its IV is then
        looked up by symbol on every prior date, so the series tracks one and
        only one contract — futures movement no longer changes which option is
        being measured.

        Returns:
            (pinned_series, anchor_symbols) where pinned_series[label] is the IV
            (in %) per date_label and anchor_symbols[label] is the pinned
            contract's symbol (e.g. "nk-2606-P-54000").
        """
        date_bars: dict[str, list[BarData]] = {}
        for bar in bars:
            if bar.iv <= 0 or bar.delta == 0 or not bar.symbol:
                continue
            date_key: str = bar.datetime.strftime("%Y-%m-%d")
            date_bars.setdefault(date_key, []).append(bar)

        return self._anchor_and_follow(date_bars, date_labels)

    def _anchor_and_follow(
        self, date_bars: dict[str, list[BarData]], date_labels: list[str]
    ) -> tuple[dict[str, list[float]], dict[str, str]]:
        """Anchor one contract per Δ-target on the latest bucket, follow its IV.

        `date_bars` maps each x-axis bucket key to that bucket's per-strike bars
        (one representative bar per contract). Works for both daily and intraday
        buckets. Returns (pinned_series, anchor_symbols) aligned to date_labels.
        """
        if not date_bars or not date_labels:
            return {}, {}

        # Anchor on the latest bucket that actually has bars.
        anchor_date: str | None = None
        for d in reversed(date_labels):
            if d in date_bars:
                anchor_date = d
                break
        if anchor_date is None:
            return {}, {}

        anchor_day_bars: list[BarData] = date_bars[anchor_date]

        anchor_symbols: dict[str, str] = {}
        for label, target_delta, _color in self.DELTA_TARGETS:
            if target_delta < 0:
                side_bars = [b for b in anchor_day_bars if b.delta < 0]
            elif target_delta > 0:
                side_bars = [b for b in anchor_day_bars if b.delta > 0]
            else:
                continue
            if not side_bars:
                continue
            best = min(side_bars, key=lambda b: abs(b.delta - target_delta))
            anchor_symbols[label] = best.symbol

        pinned_series: dict[str, list[float]] = {}
        for label, sym in anchor_symbols.items():
            values: list[float] = []
            for date_key in date_labels:
                day_bars = date_bars.get(date_key, [])
                hit: BarData | None = None
                for bar in day_bars:
                    if bar.symbol == sym:
                        hit = bar
                        break
                if hit is not None and hit.iv > 0:
                    values.append(hit.iv * 100)
                else:
                    values.append(float("nan"))
            pinned_series[label] = values

        return pinned_series, anchor_symbols

    def _build_intraday_pinned(
        self, month: str, days: int, minutes: int, date_labels: list[str],
        incremental: bool = False,
    ) -> tuple[dict[str, list[float]], dict[str, str]]:
        """Pinned (固定行使価格) series for intraday, from the 15m per-strike
        option bars, bucketed to the chosen `minutes`-minute interval and aligned to
        date_labels (the futures-based main-series buckets).

        This is by far the heaviest query in the window (every strike of 期間 at
        15m). Each bucket only keeps the latest bar per contract, so merging is
        idempotent: an incremental refresh reads from the newest bar already
        merged and leaves the closed buckets alone."""
        now: datetime = datetime.now(DB_TZ)
        key: tuple = (month, days, minutes)

        if not incremental or key != self._pin_key:
            self._pin_key = key
            self._pin_buckets = {}
            self._pin_dt = None
            start: datetime = now - timedelta(days=days)
        else:
            start = self._pin_dt or (now - timedelta(days=days))

        database: BaseDatabase = get_database()
        bars: list[BarData] = database.load_option_data(
            symbol="", exchange=Exchange.JPX,
            interval=Interval.MINUTE15, start=start, end=now,
        )
        month_bars: list[BarData] = _filter_bars_by_month(bars, month)

        # Bucket by N-hour; keep the LATEST 15m bar per contract in each bucket.
        # (load_option_data orders by symbol, not datetime, so compare dt.)
        bucket_syms: dict[str, dict[str, BarData]] = self._pin_buckets
        for bar in month_bars:
            if bar.iv <= 0 or bar.delta == 0 or not bar.symbol:
                continue
            bucket_key: str = _bucket_floor(bar.datetime, minutes).strftime(
                "%Y-%m-%d %H:%M"
            )
            syms = bucket_syms.setdefault(bucket_key, {})
            prev = syms.get(bar.symbol)
            # 15m の足は記録側が毎分同じ時刻で上書き（upsert）するので、
            # 同時刻でも新しく読んだ方で置き換える。">" だと形成中の足が
            # 最初に読んだ値のまま止まり、最後の点がリアルタイムで動かない。
            if prev is None or bar.datetime >= prev.datetime:
                syms[bar.symbol] = bar
            if self._pin_dt is None or bar.datetime > self._pin_dt:
                self._pin_dt = bar.datetime

        if self._pin_dt is None:
            # No 15m option bars anywhere in 期間: remember that, so the next
            # tick asks for the tail only instead of rescanning the window.
            self._pin_dt = now - timedelta(minutes=minutes)

        self._prune_buckets(
            bucket_syms, _bucket_floor(now - timedelta(days=days), minutes)
        )

        date_bars: dict[str, list[BarData]] = {
            k: list(v.values()) for k, v in bucket_syms.items()
        }
        return self._anchor_and_follow(date_bars, date_labels)

    @staticmethod
    def _prune_buckets(buckets: dict[str, dict], cutoff: datetime) -> None:
        """Drop cached buckets that have scrolled out of 期間.

        Bucket keys are "%Y-%m-%d %H:%M", so a string compare orders them."""
        cutoff_key: str = cutoff.strftime("%Y-%m-%d %H:%M")
        for stale in [k for k in buckets if k < cutoff_key]:
            del buckets[stale]

    def _build_intraday_series(
        self, month: str, days: int, minutes: int, incremental: bool = False
    ) -> tuple[list[str], dict[str, list[float]], dict[str, tuple[float, float, float, float]]]:
        """Resample futures minute-bar IV to `minutes`-minute buckets.

        Uses the ATM / eris Δ0.1 IV recorded on the underlying futures minute
        bars (the only intraday IV available). Returns (labels, series,
        futures_ohlc), where series keys match the ATM / Put Δ0.10 / Call Δ0.10
        DELTA_TARGETS and IVs are annualized %.

        A bucket's OHLC depends on every minute inside it, so an incremental
        refresh discards just the newest (still forming) bucket and re-reads
        the minutes from its start — the closed buckets are reused as-is.
        """
        symbol: str = f"nk-{month}"
        now: datetime = datetime.now(DB_TZ)
        cache_key: tuple = (symbol, days, minutes)

        if not incremental or cache_key != self._fut_key:
            self._fut_key = cache_key
            self._fut_buckets = {}
            start: datetime = now - timedelta(days=days)
        elif self._fut_buckets:
            newest: str = max(self._fut_buckets)
            start = self._fut_buckets[newest]["dt"]
            del self._fut_buckets[newest]
        else:
            start = now - timedelta(days=days)

        database: BaseDatabase = get_database()
        bars: list[BarData] = database.load_bar_data(
            symbol=symbol, exchange=Exchange.JPX,
            interval=Interval.MINUTE, start=start, end=now,
        )
        if not bars and not self._fut_buckets:
            return [], {}, {}

        # Bucket by N-hour floor; keep OHLC + the bucket's last IV snapshot.
        buckets: dict[str, dict] = self._fut_buckets
        for bar in bars:
            if getattr(bar, "pre_close", 0):
                self._fut_pre_close = bar.pre_close
            bdt: datetime = _bucket_floor(bar.datetime, minutes)
            key: str = bdt.strftime("%Y-%m-%d %H:%M")
            b = buckets.get(key)
            if b is None:
                buckets[key] = {
                    "dt": bdt,
                    "o": bar.open_price, "h": bar.high_price,
                    "l": bar.low_price, "c": bar.close_price,
                    "atm": bar.atm_iv, "ep": bar.eris_p_iv, "ec": bar.eris_c_iv,
                    "lvl": getattr(bar, "atm_level_iv", None),
                    "vi": getattr(bar, "n225_vi", None),
                    "vi_m1": getattr(bar, "n225_vi_m1", None),
                }
            else:
                b["h"] = max(b["h"], bar.high_price)
                b["l"] = min(b["l"], bar.low_price)
                b["c"] = bar.close_price
                # last non-zero IV snapshot in the bucket
                if bar.atm_iv:
                    b["atm"] = bar.atm_iv
                if getattr(bar, "atm_level_iv", None):
                    b["lvl"] = bar.atm_level_iv
                if bar.eris_p_iv:
                    b["ep"] = bar.eris_p_iv
                if bar.eris_c_iv:
                    b["ec"] = bar.eris_c_iv
                if getattr(bar, "n225_vi", None):
                    b["vi"] = bar.n225_vi
                if getattr(bar, "n225_vi_m1", None):
                    b["vi_m1"] = bar.n225_vi_m1

        self._prune_buckets(buckets, _bucket_floor(now - timedelta(days=days), minutes))
        if not buckets:
            return [], {}, {}

        labels: list[str] = sorted(buckets.keys())

        def _iv_list(field: str) -> list[float]:
            out: list[float] = []
            for k in labels:
                v = buckets[k].get(field)
                out.append(v * 100.0 if v else float("nan"))
            return out

        series: dict[str, list[float]] = {
            "ATM (Δ0.50)": _iv_list("atm"),
            "Put Δ0.10": _iv_list("ep"),
            "Call Δ0.10": _iv_list("ec"),
            "ATM 面の上下": _iv_list("lvl"),
            # n225_vi は既に % 単位なので 100 倍しない
            "日経VI": [
                (buckets[k].get("vi") or float("nan")) for k in labels
            ],
            "VI 1限月": [
                (buckets[k].get("vi_m1") or float("nan")) for k in labels
            ],
        }
        futures_ohlc: dict[str, tuple[float, float, float, float]] = {
            k: (buckets[k]["o"], buckets[k]["h"], buckets[k]["l"], buckets[k]["c"])
            for k in labels
        }
        return labels, series, futures_ohlc

    def _load_futures_daily_ohlc(
        self, month: str, days: int, incremental: bool = False
    ) -> dict[str, tuple[float, float, float, float]]:
        """Load futures 1-min bars for nk-{month} and aggregate to daily OHLC.

        Returns {date_str: (open, high, low, close)} e.g.
        {"2026-04-08": (57000.0, 57400.0, 56800.0, 57250.0)}.
        Night session (17:00+) belongs to the next day's session, so a session
        spans from the previous day 17:00 to that day's ~15:40 close.

        Aggregation is a running max/min/last, so an incremental refresh just
        keeps folding the newest minutes into the cached sessions.
        """
        symbol: str = f"nk-{month}"
        now: datetime = datetime.now(DB_TZ)
        cache_key: tuple = (symbol, days)
        end: datetime = now

        if not incremental or cache_key != self._ohlc_key or not self._ohlc:
            self._ohlc_key = cache_key
            self._ohlc = {}
            self._ohlc_dt = None
            self._daily_vi = {}
            self._daily_vi_m1 = {}
            start: datetime = now - timedelta(days=days)
        else:
            start = self._ohlc_dt or (now - timedelta(days=days))

        database: BaseDatabase = get_database()
        bars: list[BarData] = database.load_bar_data(
            symbol=symbol,
            exchange=Exchange.JPX,
            interval=Interval.MINUTE,
            start=start,
            end=end,
        )

        # Bars come sorted ascending, so within a session the first bar gives
        # the open and the last gives the close.
        ohlc: dict[str, tuple[float, float, float, float]] = self._ohlc
        for bar in bars:
            if self._ohlc_dt is None or bar.datetime > self._ohlc_dt:
                self._ohlc_dt = bar.datetime
            if getattr(bar, "pre_close", 0):
                self._fut_pre_close = bar.pre_close
            if bar.datetime.hour >= 17:
                session_dt = bar.datetime + timedelta(days=1)
            else:
                session_dt = bar.datetime
            date_key: str = session_dt.strftime("%Y-%m-%d")
            if getattr(bar, "n225_vi", None):
                self._daily_vi[date_key] = bar.n225_vi
            if getattr(bar, "n225_vi_m1", None):
                self._daily_vi_m1[date_key] = bar.n225_vi_m1

            prev = ohlc.get(date_key)
            if prev is None:
                ohlc[date_key] = (
                    bar.open_price, bar.high_price, bar.low_price, bar.close_price
                )
            else:
                o, h, l, _c = prev
                ohlc[date_key] = (
                    o,
                    max(h, bar.high_price),
                    min(l, bar.low_price),
                    bar.close_price,
                )

        cutoff: str = (now - timedelta(days=days)).strftime("%Y-%m-%d")
        for stale in [d for d in ohlc if d < cutoff]:
            del ohlc[stale]
        for daily_vi in (self._daily_vi, self._daily_vi_m1):
            for stale in [d for d in daily_vi if d < cutoff]:
                del daily_vi[stale]

        return ohlc

    def _load_futures_daily_close(
        self, month: str, days: int
    ) -> dict[str, float]:
        """Daily close per session date, derived from the daily OHLC."""
        return {
            d: ohlc[3]
            for d, ohlc in self._load_futures_daily_ohlc(month, days).items()
        }

    def _load_daily_option_bars(
        self, days: int, incremental: bool
    ) -> list[BarData]:
        """Option DAILY bars of 期間, reusing what previous refreshes loaded.

        Same result as _load_option_bars_with_today(days), but cached: a closed
        session's DAILY bar never changes, so an incremental (自動更新) refresh
        re-reads only

          * DAILY bars newer than the newest one already cached (normally just
            the current session, once the recorder writes it), and
          * the MINUTE fallback bars recorded since the previous refresh — only
            the newest bar per contract is used, so re-reading minutes that
            were already folded in is pure waste.

        Real DAILY bars and the MINUTE fallback are kept apart so the fallback
        can keep being replaced until the session's own DAILY bar shows up.
        """
        now: datetime = datetime.now(DB_TZ)
        # 17:00以降はナイトセッション開始 = 翌営業日のデータ
        session_date: datetime = now + timedelta(days=1) if now.hour >= 17 else now
        session_str: str = session_date.strftime("%Y-%m-%d")
        # DAILYバーは翌日15:45で保存されるため、endを翌日末まで拡張
        end: datetime = session_date.replace(
            hour=23, minute=59, second=59, microsecond=0
        )

        full: bool = not incremental or self._daily_key != days
        if full:
            self._daily_key = days
            self._daily_bars = {}
            self._daily_dt = None
            self._fallback_bars = {}
            self._fallback_dt = None
            start: datetime = now - timedelta(days=days)
        else:
            start = self._daily_dt or (now - timedelta(days=days))

        database: BaseDatabase = get_database()
        for bar in database.load_option_data(
            symbol="",
            exchange=Exchange.JPX,
            interval=Interval.DAILY,
            start=start,
            end=end,
        ):
            self._daily_bars.setdefault(
                bar.datetime.strftime("%Y-%m-%d"), {}
            )[bar.symbol] = bar
            if self._daily_dt is None or bar.datetime > self._daily_dt:
                self._daily_dt = bar.datetime

        cutoff: str = (now - timedelta(days=days)).strftime("%Y-%m-%d")
        for stale in [d for d in self._daily_bars if d < cutoff]:
            del self._daily_bars[stale]

        # 現在のセッション日のDAILYバーが無ければMINUTEバーで補完する
        if session_str not in self._daily_bars:
            self._merge_minute_fallback(now, full)
        else:
            self._fallback_bars = {}
            self._fallback_dt = None

        bars: list[BarData] = []
        for date_key in sorted(self._daily_bars):
            bars.extend(self._daily_bars[date_key].values())

        if self._fallback_bars:
            # セッション日の15:45として統一（キャッシュ側は元のdatetimeを保つ）
            session_dt: datetime = session_date.replace(
                hour=15, minute=45, second=0, microsecond=0
            )
            for bar in self._fallback_bars.values():
                stamped: BarData = copy.copy(bar)
                stamped.datetime = session_dt
                stamped.interval = Interval.DAILY
                bars.append(stamped)

        return bars

    def _merge_minute_fallback(self, now: datetime, full: bool) -> None:
        """Keep the newest MINUTE bar per contract for the current session.

        On a full refresh this reads from the night-session open (17:00); on an
        incremental one it reads only from the newest bar already merged."""
        if full or self._fallback_dt is None:
            base: datetime = now if now.hour >= 17 else now - timedelta(days=1)
            start: datetime = base.replace(
                hour=17, minute=0, second=0, microsecond=0
            )
            self._fallback_bars = {}
        else:
            start = self._fallback_dt

        for bar in get_database().load_option_data(
            symbol="",
            exchange=Exchange.JPX,
            interval=Interval.MINUTE,
            start=start,
            end=now,
        ):
            existing = self._fallback_bars.get(bar.symbol)
            # 同時刻の足が上書きされていても新しく読んだ方を使う
            if existing is None or bar.datetime >= existing.datetime:
                self._fallback_bars[bar.symbol] = bar
            if self._fallback_dt is None or bar.datetime > self._fallback_dt:
                self._fallback_dt = bar.datetime

    def run_analysis(
        self, *_args, show_warnings: bool = True, incremental: bool = False
    ) -> None:
        # *_args absorbs the bool emitted by QPushButton.clicked. show_warnings
        # is False for background auto-refresh so it never pops modal dialogs.
        # incremental is True only for 自動更新: the loaders then reuse what they
        # already aggregated and query just the newest bars, so a tick does not
        # re-read all of 期間 on the GUI thread. 更新 (and any control change)
        # still does a full reload.
        # Stamp the refresh time (manual or auto) so updates are confirmable.
        self.last_update_label.setText(
            "最終更新: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        days: int = self.days_spin.value()
        interval_label: str = self.interval_combo.currentText()
        # 限月 is discovered from the option chain, which intraday does not
        # otherwise need — so only re-read the chain when it is actually used
        # (1D) or when the combo has not been filled in yet.
        needs_chain: bool = (
            interval_label == "1D" or self.month_combo.count() <= 1 or not incremental
        )

        if needs_chain:
            all_bars: list[BarData] = self._load_daily_option_bars(days, incremental)
            if not all_bars:
                if show_warnings:
                    QtWidgets.QMessageBox.warning(
                        self,
                        "データなし",
                        f"過去{days}日間のオプションデータが見つかりません",
                        QtWidgets.QMessageBox.Ok,
                    )
                return
            _populate_month_combo(self.month_combo, all_bars)
        else:
            all_bars = []

        month: str = self.month_combo.currentText()
        futures_month: str = month if month != "全て" else ""

        futures_ohlc: dict[str, tuple[float, float, float, float]] = {}
        pinned_series: dict[str, list[float]] = {}
        anchor_symbols: dict[str, str] = {}
        # ピン留め is the heaviest query of all (every strike of 期間); skip it
        # entirely while the overlay is off, it is unused then.
        want_pinned: bool = self.pinned_check.isChecked()

        if interval_label == "1D":
            # Daily: per-strike option chain interpolation (current behaviour).
            bars: list[BarData] = _filter_bars_by_month(all_bars, month)
            date_labels, series = self.build_series(bars)
            if not date_labels:
                return
            if want_pinned:
                pinned_series, anchor_symbols = self.build_strike_anchored_series(
                    bars, date_labels
                )
            if futures_month:
                futures_ohlc = self._load_futures_daily_ohlc(
                    futures_month, days, incremental
                )
                series["日経VI"] = [
                    self._daily_vi.get(d, float("nan")) for d in date_labels
                ]
                series["VI 1限月"] = [
                    self._daily_vi_m1.get(d, float("nan")) for d in date_labels
                ]
        else:
            # Intraday: resample the futures minute-bar IV to the chosen interval.
            if not futures_month:
                if show_warnings:
                    QtWidgets.QMessageBox.warning(
                        self, "限月未選択",
                        "時間足(intraday)では限月を選択してください（「全て」不可）",
                        QtWidgets.QMessageBox.Ok,
                    )
                return
            minutes: int = {
                "30m": 30, "1H": 60, "2H": 120, "4H": 240, "8H": 480, "12H": 720,
            }[interval_label]
            date_labels, series, futures_ohlc = self._build_intraday_series(
                futures_month, days, minutes, incremental
            )
            if not date_labels:
                if show_warnings:
                    QtWidgets.QMessageBox.warning(
                        self, "データなし",
                        f"nk-{futures_month} の分足データが見つかりません",
                        QtWidgets.QMessageBox.Ok,
                    )
                return
            # Pinned (固定行使価格) from the recorded 15m per-strike option bars.
            if want_pinned:
                pinned_series, anchor_symbols = self._build_intraday_pinned(
                    futures_month, days, minutes, date_labels, incremental
                )

        futures_prices: dict[str, float] = {d: v[3] for d, v in futures_ohlc.items()}

        delta_selection: str = self.delta_combo.currentText()
        self.update_chart(
            date_labels, series, delta_selection,
            futures_prices, pinned_series, anchor_symbols, futures_ohlc,
        )

    @staticmethod
    def _draw_iv_axis_tags(
        ax, tags: list[tuple[float, float, str]], draw_ax=None,
        avoid_px: list[float] | None = None,
    ) -> None:
        """各線の現在IVを右のY軸の内側（グラフ側）に札（例: 28.2）として表示する。

        右軸の外側は先物の目盛りなので、札はグラフの内側に置いて重ねない。
        tags は (最後の点のx, 値, 色)。札と最後の点は細い点線でつなぐ。
        値が近い札は重ならないよう上下にずらす。avoid_px（先物の現在値の札など、同じ列にある
        札の画面Y座標）とも重ならないようにずらす。draw_ax を省くと ax に
        描く（IV軸は先物の twin 軸より前面なので、先物の線より手前に出る）。
        """
        draw_ax = draw_ax if draw_ax is not None else ax
        if not tags:
            return
        y0, y1 = ax.get_ylim()
        # 札は (x, 値, 色) か (x, 値, 色, 最後の差分) か
        # (x, 値, 色, 最後の差分, 減衰か)。差分は接続線の上に出す。
        # 減衰の札は塗りつぶさず、黒地に色の枠・色の文字で本線の札と区別する。
        tags = [
            (
                t[0], t[1], t[2],
                t[3] if len(t) > 3 else None,
                bool(t[4]) if len(t) > 4 else False,
            )
            for t in tags if y0 <= t[1] <= y1
        ]
        if not tags:
            return

        # 札は軸の外（右の IV目盛りの列）に置くので、グラフの右に余白は
        # 取らない。最後の点から軸の右端まで点線でつなぐ。

        to_px = ax.transData.transform
        from_px = ax.transData.inverted().transform
        min_gap_px: float = 15.0
        items = sorted(
            ((to_px((0, v))[1], lx, v, c, d, k) for lx, v, c, d, k in tags),
            key=lambda t: t[0],
        )
        avoid: list[float] = sorted(avoid_px or [])
        placed: list[float] = []
        for py, _lx, _v, _c, _d, _k in items:
            if placed and py - placed[-1] < min_gap_px:
                py = placed[-1] + min_gap_px
            for r in avoid:
                if abs(py - r) < min_gap_px:
                    py = r + min_gap_px
            placed.append(py)
        # 上にはみ出したら、上端から下へ並べ直す（避ける札も守る）
        top_px: float = ax.transAxes.transform((0, 1))[1] - min_gap_px / 2
        if placed and placed[-1] > top_px:
            ceiling: float = top_px
            for i in range(len(placed) - 1, -1, -1):
                py = min(placed[i], ceiling)
                for r in reversed(avoid):
                    if abs(py - r) < min_gap_px:
                        py = r - min_gap_px
                placed[i] = py
                ceiling = py - min_gap_px

        trans = blended_transform_factory(ax.transAxes, ax.transData)
        fig = ax.figure
        # 札は軸の右端のすぐ外、差分はその右（どちらも IV目盛りの列の中）
        tag_trans = offset_copy(trans, fig=fig, x=3, y=0, units="points")
        diff_trans = offset_copy(trans, fig=fig, x=36, y=0, units="points")
        for (_py_orig, lx, v, c, d, is_decay), py in zip(items, placed):
            y_tag: float = from_px((0, py))[1]
            if is_decay:
                text_color: str = c
                tag_bbox = dict(boxstyle="round,pad=0.18", fc="black", ec=c,
                                lw=1.0, alpha=0.9)
                link_style = (0, (1, 2))
                link_alpha: float = 0.6
            else:
                text_color = "black"
                tag_bbox = dict(boxstyle="round,pad=0.18", fc=c, ec="none", alpha=0.95)
                link_style = (0, (2, 2))
                link_alpha = 0.9
            draw_ax.annotate(
                f"{v:.1f}",
                xy=(lx, v), xycoords="data",
                xytext=(1.0, y_tag), textcoords=tag_trans,
                ha="left", va="center", fontsize=9, fontweight="bold",
                color=text_color, zorder=8, annotation_clip=False,
                bbox=tag_bbox,
                # 最後の点 → 札 をつなぐ線
                arrowprops=dict(
                    arrowstyle="-", color=c, lw=0.9, alpha=link_alpha,
                    linestyle=link_style, shrinkA=0, shrinkB=2,
                ),
            )
            if d is not None:
                # 札の右に、最後の差分（0.5 未満でも出す）
                draw_ax.text(
                    1.0, y_tag, f"{d:+.1f}", transform=diff_trans,
                    ha="left", va="center", fontsize=8, fontweight="bold",
                    color=c, zorder=8, clip_on=False,
                    bbox=dict(boxstyle="square,pad=0.1", fc="black",
                              alpha=0.7, ec="none"),
                )

    def update_chart(
        self,
        date_labels: list[str],
        series: dict[str, list[float]],
        delta_selection: str,
        futures_prices: dict[str, float] | None = None,
        pinned_series: dict[str, list[float]] | None = None,
        anchor_symbols: dict[str, str] | None = None,
        futures_ohlc: dict[str, tuple[float, float, float, float]] | None = None,
    ) -> None:
        self.fig.clear()
        if pinned_series is None:
            pinned_series = {}
        if anchor_symbols is None:
            anchor_symbols = {}
        # 右側は「IV目盛り → 先物の価格目盛り」の順。先物の軸と札（前日終値・
        # σの値段）はこの分（pt）だけ外側にずらして、IV目盛りと重ねない。
        fut_axis_off: float = self.FUT_AXIS_OFFSET_PT

        x = np.arange(len(date_labels))

        if delta_selection == "全デルタ":
            plot_targets = list(self.DELTA_TARGETS)
        else:
            plot_targets = [t for t in self.DELTA_TARGETS if t[0] == delta_selection]

        # Display order (legend & lines): Put → ATM → Call (unknown labels last).
        _display_order = {"Put Δ0.10": 0, "ATM (Δ0.50)": 1, "Call Δ0.10": 2}
        plot_targets.sort(key=lambda t: _display_order.get(t[0], 99))

        show_decay: bool = self.decay_check.isChecked()
        show_envelope: bool = self.envelope_check.isChecked()
        show_skew: bool = self.skew_check.isChecked()
        show_pinned: bool = self.pinned_check.isChecked() and bool(pinned_series)
        show_delta_lines: bool = self.delta_lines_check.isChecked()
        # ATM のデルタ線・ピン留め線（残像・理論減衰・差分を含む）を出すか
        show_atm: bool = self.atm_check.isChecked()
        envelope_window: int = 20

        atm_label: str = "ATM (Δ0.50)"
        skew_series: dict[str, list[float]] = {}
        if atm_label in series:
            atm_vals = series[atm_label]
            for label in series:
                if label == atm_label:
                    continue
                skew_series[label] = [
                    (v - a) if not (np.isnan(v) or np.isnan(a)) else float("nan")
                    for v, a in zip(series[label], atm_vals)
                ]

        skew_targets: list[tuple[str, float, str]] = [
            t for t in plot_targets if t[0] != atm_label and t[0] in skew_series
        ]
        has_skew_plot: bool = show_skew and bool(skew_targets)

        # Build a vertical stack of subplots based on which overlays are enabled.
        #   row 0: main IV chart (always present)
        #   row 1: skew subplot (optional)
        height_ratios: list[int] = [6]
        if has_skew_plot:
            height_ratios.append(2)

        ax_skew = None
        ax_skew_right = None
        if len(height_ratios) == 1:
            ax = self.fig.add_subplot(111)
        else:
            gs = self.fig.add_gridspec(
                len(height_ratios), 1, height_ratios=height_ratios, hspace=0.08
            )
            ax = self.fig.add_subplot(gs[0, 0])
            row_idx = 1
            if has_skew_plot:
                ax_skew = self.fig.add_subplot(gs[row_idx, 0], sharex=ax)
                row_idx += 1

        def _compute_theory(arr: np.ndarray) -> np.ndarray | None:
            """Return the 1/√t decay theory curve from the most-recent peak, or None."""
            valid_mask = ~np.isnan(arr)
            if valid_mask.sum() < 3:
                return None
            peak_idx = int(np.nanargmax(arr))
            peak_v = float(arr[peak_idx])
            base_v = float(np.nanmin(arr))
            spike = peak_v - base_v
            if spike <= 0:
                return None
            theory = np.full(len(arr), np.nan)
            for j in range(peak_idx, len(arr)):
                theory[j] = base_v + spike / np.sqrt(j - peak_idx + 1)
            return theory

        # 各線の現在IV（最後の有効値）— 右のY軸の内側に札として出す。
        # (最後の点のx, 値, 色)
        iv_axis_tags: list[tuple] = []
        # デルタ線（ATM / Put / Call）の札。ピン留め線の札がある系列は出さない。
        delta_tags: dict[str, tuple] = {}

        def _last_valid(vals) -> tuple[float, float] | None:
            """最後の有効な点 (x, 値)。"""
            for i in range(len(vals) - 1, -1, -1):
                v = vals[i]
                if v is not None and not np.isnan(v):
                    return float(x[i]), float(v)
            return None

        def _last_diff(vals) -> tuple[int, float | None]:
            """最後の有効な点の添字と、その1本前との差分（1本前が欠測なら None）。
            札への接続線の上に出す差分（0.5 未満でも出す）に使う。"""
            for i in range(len(vals) - 1, -1, -1):
                v = vals[i]
                if v is not None and not np.isnan(v):
                    if i >= 1 and not np.isnan(vals[i - 1]):
                        return i, float(v - vals[i - 1])
                    return i, None
            return -1, None

        def _add_decay_tag(theory: np.ndarray, tag_color: str) -> None:
            """理論減衰の現在値（最後の有効値）を右の IV目盛りの列に札で出す。"""
            last_theory = _last_valid(theory)
            if last_theory is not None:
                iv_axis_tags.append((*last_theory, tag_color, None, True))

        def _draw_envelope(vals: list[float], env_color: str) -> None:
            """IV残像: 直近 envelope_window 本の高値・安値の帯（線の後ろ）。"""
            arr_e = np.array(vals, dtype=float)
            n = len(arr_e)
            roll_hi = np.full(n, np.nan)
            roll_lo = np.full(n, np.nan)
            for i in range(n):
                j0 = max(0, i - envelope_window + 1)
                window = arr_e[j0:i + 1]
                valid = window[~np.isnan(window)]
                if valid.size:
                    roll_hi[i] = valid.max()
                    roll_lo[i] = valid.min()
            mask = ~(np.isnan(roll_hi) | np.isnan(roll_lo))
            if mask.any():
                ax.fill_between(
                    x, roll_lo, roll_hi, where=mask,
                    color=env_color, alpha=0.2, linewidth=0,
                )

        for label, target_delta, color in plot_targets:
            if not show_delta_lines:
                break
            if label == atm_label and not show_atm:
                continue
            values: list[float] = series[label]
            last_iv = _last_valid(values)
            _last_idx, last_diff = _last_diff(values)
            if last_iv is not None:
                # ピン留めの札が出るときはそちらを残す（値がほぼ同じため）
                delta_tags[label] = (*last_iv, color, last_diff)

            # IV残像 (rolling high/low band) — plotted behind the line
            if show_envelope:
                _draw_envelope(values, color)

            ax.plot(x, values, color=color, linewidth=1.5, label=label, marker=".", markersize=3)

            # IV理論減衰 — from most-recent peak, decay ∝ 1/√(t+1)
            if show_decay:
                arr = np.array(values, dtype=float)
                theory = _compute_theory(arr)
                if theory is not None:
                    ax.plot(
                        x, theory,
                        color=color, linewidth=1.0, linestyle="--",
                        alpha=0.7, label=f"{label} 理論減衰",
                    )
                    _add_decay_tag(theory, color)

            # 前日比テキストを表示
            fs: int = 11 if delta_selection != "全デルタ" else 9
            for i in range(1, len(values)):
                prev_val: float = values[i - 1]
                curr_val: float = values[i]
                if np.isnan(prev_val) or np.isnan(curr_val):
                    continue
                diff_val: float = curr_val - prev_val
                # 0.5 未満は出さない（最後の差分は札への接続線の上に必ず出る）
                if abs(diff_val) < self.DIFF_LABEL_MIN:
                    continue
                mid_x: float = (x[i - 1] + x[i]) / 2
                mid_y: float = (prev_val + curr_val) / 2
                ax.text(
                    mid_x, mid_y, f"{diff_val:+.1f}",
                    ha="center", va="bottom", fontsize=fs,
                    color=color, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=1),
                )

        # --- ATM の面の上下だけのIV -----------------------------------------
        # 前日と同じモネネス（K / F）で測り直した今日のIV水準。ATM線との差が
        # 「滑り」なので、2本の開き方がそのまま「本物の買われ方」になる。
        level_values = series.get("ATM 面の上下")
        if self.level_check.isChecked() and level_values:
            level_arr = np.array(level_values, dtype=float)
            if np.any(~np.isnan(level_arr)):
                last_level = _last_valid(level_values)
                if last_level is not None:
                    iv_axis_tags.append(
                        (*last_level, "#ffd600", _last_diff(level_values)[1])
                    )
                ax.plot(
                    x, level_values,
                    color="#ffd600", linewidth=1.6,
                    linestyle=(0, (6, 2, 1, 2)), alpha=0.95,
                    label="ATM 面の上下（滑り除く）",
                    marker=".", markersize=3,
                )
                # IV理論減衰（面の上下）— 直近のピークから 1/√t。
                # 本線が一点鎖線なので、点線で区別する。
                if self.level_decay_check.isChecked():
                    level_theory = _compute_theory(level_arr)
                    if level_theory is not None:
                        ax.plot(
                            x, level_theory,
                            color="#ffd600", linewidth=1.0, linestyle=":",
                            alpha=0.8, label="ATM 面の上下 理論減衰",
                        )
                        _add_decay_tag(level_theory, "#ffd600")

        # --- 日経VI（n225_vi）・VI 1限月（n225_vi_m1）----------------------
        vi_shown: dict[str, list[float]] = {}       # カーソルに出すVI
        for vi_label, vi_check, vi_color in (
            ("日経VI", self.vi_check, self.VI_COLOR),
            ("VI 1限月", self.vi_m1_check, self.VI_M1_COLOR),
        ):
            vi_values = series.get(vi_label)
            if not vi_check.isChecked() or not vi_values:
                continue
            vi_shown[vi_label] = vi_values
            if np.any(~np.isnan(np.array(vi_values, dtype=float))):
                last_vi = _last_valid(vi_values)
                _vi_idx, vi_last_diff = _last_diff(vi_values)
                if last_vi is not None:
                    iv_axis_tags.append((*last_vi, vi_color, vi_last_diff))
                # 残像（デルタ線と同じ: 直近20本の高値・安値の帯）
                if show_envelope:
                    _draw_envelope(vi_values, vi_color)
                ax.plot(
                    x, vi_values,
                    color=vi_color, linewidth=1.6, alpha=0.95,
                    label=vi_label, marker="x", markersize=4,   # ピン留め線と同じ ×
                )
                # IV理論減衰（デルタ線と同じ: 直近のピークから 1/√t で減衰）
                if self.vi_decay_check.isChecked():
                    vi_theory = _compute_theory(np.array(vi_values, dtype=float))
                    if vi_theory is not None:
                        ax.plot(
                            x, vi_theory,
                            color=vi_color, linewidth=1.0, linestyle="--",
                            alpha=0.7, label=f"{vi_label} 理論減衰",
                        )
                        _add_decay_tag(vi_theory, vi_color)
                # 前の足との差分を線の上に表示（デルタ線と同じ書き方）。
                fs_vi: int = 11 if delta_selection != "全デルタ" else 9
                for i in range(1, len(vi_values)):
                    prev_v: float = vi_values[i - 1]
                    curr_v: float = vi_values[i]
                    if np.isnan(prev_v) or np.isnan(curr_v):
                        continue
                    # 0.5 未満は出さない（最後の差分は接続線の上に必ず出る）
                    if abs(curr_v - prev_v) < self.DIFF_LABEL_MIN:
                        continue
                    ax.text(
                        (x[i - 1] + x[i]) / 2, (prev_v + curr_v) / 2,
                        f"{curr_v - prev_v:+.1f}",
                        ha="center", va="bottom", fontsize=fs_vi,
                        color=vi_color, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=1),
                    )

        # --- Strike-anchored (pinned) IV — dotted line on the main IV chart ---
        # Tracks one specific contract per Δ-target so its IV move is not
        # contaminated by the chain rolling along the smile when futures move.
        if show_pinned:
            # Distinct colours for the pinned lines so they don't blend with the
            # normal delta lines (ATM=white / Put=cyan / Call=orange).
            pinned_colors: dict[str, str] = {
                "ATM (Δ0.50)": "#00c853",   # green
                "Put Δ0.10": "#c6ff00",     # lime
                "Call Δ0.10": "#e040fb",    # magenta
            }
            for label, target_delta, color in plot_targets:
                if label == atm_label and not show_atm:
                    continue
                pinned_values = pinned_series.get(label)
                if not pinned_values:
                    continue
                arr = np.array(pinned_values, dtype=float)
                if not np.any(~np.isnan(arr)):
                    continue
                pin_color: str = pinned_colors.get(label, color)
                last_pin = _last_valid(pinned_values)
                _pin_idx, pin_last_diff = _last_diff(pinned_values)
                if last_pin is not None:
                    iv_axis_tags.append((*last_pin, pin_color, pin_last_diff))
                    delta_tags.pop(label, None)
                anchor_sym = anchor_symbols.get(label, "")
                # Pull strike out of "nk-2606-P-54000" → "54000" for the legend.
                # デルタ線を隠しているときは、残像をピン留め線の方に出す
                # （デルタ線の残像と2重にならないよう、表示中は出さない）。
                if show_envelope and not show_delta_lines:
                    _draw_envelope(pinned_values, pin_color)
                strike_str: str = anchor_sym.split("-")[-1] if anchor_sym else ""
                pinned_label: str = f"{label} ピン留め(K={strike_str})" if strike_str else f"{label} ピン留め"
                ax.plot(
                    x, pinned_values,
                    color=pin_color, linewidth=1.6, linestyle="--",
                    alpha=0.95, label=pinned_label,
                    marker="x", markersize=4,
                )

                # IV理論減衰（ピン留め線）— 直近のピークから 1/√t。
                # ピン留め線自体が破線なので、こちらは点線で区別する。
                if self.pinned_decay_check.isChecked():
                    pin_theory = _compute_theory(arr)
                    if pin_theory is not None:
                        ax.plot(
                            x, pin_theory,
                            color=pin_color, linewidth=1.0, linestyle=":",
                            alpha=0.8, label=f"{label} ピン留め 理論減衰",
                        )
                        _add_decay_tag(pin_theory, pin_color)

                # 前日差（固定ストライクの日次IV差）をピン留め線上に表示。
                # デルタ線のラベルと重ならないよう点の下側 (va="top") に置く。
                fs_pin: int = 11 if delta_selection != "全デルタ" else 9
                for i in range(1, len(pinned_values)):
                    prev_v: float = pinned_values[i - 1]
                    curr_v: float = pinned_values[i]
                    if np.isnan(prev_v) or np.isnan(curr_v):
                        continue
                    # 0.5 未満は出さない（最後の差分は接続線の上に必ず出る）
                    if abs(curr_v - prev_v) < self.DIFF_LABEL_MIN:
                        continue
                    ax.text(
                        (x[i - 1] + x[i]) / 2, (prev_v + curr_v) / 2,
                        f"{curr_v - prev_v:+.1f}",
                        ha="center", va="top", fontsize=fs_pin,
                        # Match the distinct pinned-line colour so the label is
                        # tied to the pinned line, not the normal strike line.
                        color=pin_color, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=1),
                    )

        # ピン留めの札が無い系列だけ、デルタ線の札を出す。
        iv_axis_tags.extend(delta_tags.values())

        ax.legend(loc="upper left", fontsize=8, framealpha=0.7)
        ax.grid(True, alpha=0.3)

        # --- Skew subplot: (IV at target Δ) − (IV at ATM) ---
        # Put (negative Δ) and Call (positive Δ) skews live on very different
        # scales (Put ≈ +10, Call ≈ -2), so when both are visible we put Put
        # on the left axis and Call on a twin right axis to remove the gap.
        if ax_skew is not None:
            has_put_skew: bool = any(td < 0 for _, td, _ in skew_targets)
            has_call_skew: bool = any(td > 0 for _, td, _ in skew_targets)
            use_twin_skew: bool = has_put_skew and has_call_skew
            if use_twin_skew:
                ax_skew_right = ax_skew.twinx()

            skew_legend_lines: list = []
            for label, target_delta, color in skew_targets:
                skew_values: list[float] = skew_series[label]
                target_ax = ax_skew_right if (use_twin_skew and target_delta > 0) else ax_skew
                line, = target_ax.plot(
                    x, skew_values,
                    color=color, linewidth=1.5,
                    label=f"{label} − ATM",
                    marker=".", markersize=3,
                )
                skew_legend_lines.append(line)

                # 前日比 on the skew line too — placed on the same axis as the line
                fs_skew: int = 9
                for i in range(1, len(skew_values)):
                    prev_v = skew_values[i - 1]
                    curr_v = skew_values[i]
                    if np.isnan(prev_v) or np.isnan(curr_v):
                        continue
                    diff_v = curr_v - prev_v
                    if abs(diff_v) < 0.05:
                        continue
                    mid_x_s = (x[i - 1] + x[i]) / 2
                    mid_y_s = (prev_v + curr_v) / 2
                    target_ax.text(
                        mid_x_s, mid_y_s, f"{diff_v:+.1f}",
                        ha="center", va="bottom", fontsize=fs_skew,
                        color=color, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=1),
                    )

            ax_skew.axhline(0, color="#ffffff", linewidth=0.6, alpha=0.5)
            ax_skew.legend(
                skew_legend_lines,
                [ln.get_label() for ln in skew_legend_lines],
                loc="upper left", fontsize=8, framealpha=0.7,
            )
            ax_skew.grid(True, alpha=0.3)
            if use_twin_skew:
                ax_skew.set_ylabel("Put − ATM", fontsize=9)
                ax_skew_right.set_ylabel("Call − ATM", fontsize=9)
                ax_skew_right.tick_params(axis="y", labelsize=8)
            else:
                ax_skew.set_ylabel("スキュー\n(IV − ATM)", fontsize=9)
            ax_skew.tick_params(axis="y", labelsize=8)

        # Tighten skew Y-axis to the actual IV−ATM data range (ignore theory
        # decay overlay so the dashed reference can't stretch the view).
        # When the twin axis is in play, each side gets its own tight bounds.
        def _tight_ylim(target_ax, vals: list[float]) -> None:
            if not vals:
                return
            lo: float = min(vals)
            hi: float = max(vals)
            pad: float = (hi - lo) * 0.08 if hi > lo else 0.5
            target_ax.set_ylim(lo - pad, hi + pad)

        if ax_skew is not None and skew_targets:
            if ax_skew_right is not None:
                left_vals: list[float] = [
                    v
                    for lbl, td, _ in skew_targets if td < 0
                    for v in skew_series.get(lbl, []) if not np.isnan(v)
                ]
                right_vals: list[float] = [
                    v
                    for lbl, td, _ in skew_targets if td > 0
                    for v in skew_series.get(lbl, []) if not np.isnan(v)
                ]
                _tight_ylim(ax_skew, left_vals)
                _tight_ylim(ax_skew_right, right_vals)
            else:
                all_vals: list[float] = [
                    v
                    for lbl, _, _ in skew_targets
                    for v in skew_series.get(lbl, []) if not np.isnan(v)
                ]
                _tight_ylim(ax_skew, all_vals)

        # Plot futures price on secondary Y-axis as daily OHLC candlesticks.
        futures_values: list[float] = []
        if futures_prices:
            for d in date_labels:
                price = futures_prices.get(d, float("nan"))
                futures_values.append(price)

        # 「先物」OFF: 先物を描かない（ax2 が None のままなので、現在値・
        # 前日終値・σ線・カーソルの先物値もまとめて出ない）。
        show_futures: bool = self.futures_check.isChecked()
        if not show_futures:
            futures_values = []

        ax2 = None
        if show_futures and futures_ohlc and any(d in futures_ohlc for d in date_labels):
            # Candles drawn exactly like 株価チャート's CandleItem:
            #   陽線 = UP_COLOR filled, 陰線 = DOWN_COLOR hollow, 1px ヒゲ.
            #
            # They are painted into the IV axes (not the twin) through a
            # price→axes-fraction transform, because matplotlib paints one
            # whole axes before the other: anything in the twin ends up under
            # the primary axes' grid, and the grey grid then cuts through the
            # ヒゲ. With every artist in one axes a single z-stack holds:
            #   grid (axisbelow) → 先物 → option IV lines.
            up_color: str = "#ff4b4b"       # 陽線 (close >= open) — 株価チャット UP_COLOR
            down_color: str = "#4bffff"     # 陰線 (close < open) — 株価チャット DOWN_COLOR
            body_w: float = 0.6

            ohlc_points: list[tuple[int, tuple[float, float, float, float]]] = [
                (xi, futures_ohlc[d])
                for xi, d in enumerate(date_labels) if d in futures_ohlc
            ]
            lo: float = min(v[2] for _, v in ohlc_points)
            hi: float = max(v[1] for _, v in ohlc_points)
            pad: float = (hi - lo) * 0.05 or 1.0
            lo -= pad
            hi += pad
            span: float = hi - lo or 1.0

            # The twin only carries the right-hand price axis now.
            ax2 = ax.twinx()
            ax2.set_ylim(lo, hi)
            ax2.grid(False)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)

            ax.set_axisbelow(True)          # grid under every artist
            iv_ylim: tuple[float, float] = ax.get_ylim()
            trans = ax.get_xaxis_transform()        # x = data, y = axes fraction

            def _fy(price: float) -> float:
                return (price - lo) / span

            for xi, (o, h, l, c) in ohlc_points:
                up: bool = c >= o
                color: str = up_color if up else down_color
                body_top: float = max(o, c)
                body_bottom: float = min(o, c)
                # ヒゲ: only the shadows outside the body, so nothing runs
                # through a hollow 陰線 (CandleItem's black body hides it).
                if h > body_top:
                    ax.add_line(Line2D(
                        [xi, xi], [_fy(body_top), _fy(h)], transform=trans,
                        color=color, linewidth=PEN_WIDTH_PX, zorder=1.2,
                    ))
                if body_bottom > l:
                    ax.add_line(Line2D(
                        [xi, xi], [_fy(l), _fy(body_bottom)], transform=trans,
                        color=color, linewidth=PEN_WIDTH_PX, zorder=1.2,
                    ))
                if body_top == body_bottom:
                    # Doji: a flat line, as in CandleItem (both shadows above
                    # already meet at it, so the wick reads as one line)
                    ax.add_line(Line2D(
                        [xi - body_w / 2, xi + body_w / 2],
                        [_fy(o), _fy(o)], transform=trans,
                        color=color, linewidth=PEN_WIDTH_PX, zorder=1.3,
                    ))
                else:
                    ax.add_patch(Rectangle(
                        (xi - body_w / 2, _fy(body_bottom)), body_w,
                        _fy(body_top) - _fy(body_bottom), transform=trans,
                        facecolor=color if up else "none",
                        edgecolor=color, linewidth=PEN_WIDTH_PX, zorder=1.3,
                    ))

            ax.set_ylim(iv_ylim)            # the candles must not rescale IV
            ax2.set_ylabel("先物価格", color="#66ff66")
            ax2.tick_params(axis="y", labelcolor="#66ff66")
            ax2.legend(
                handles=[
                    Patch(facecolor=up_color, edgecolor=up_color, label="先物 陽線"),
                    Patch(facecolor="none", edgecolor=down_color, label="先物 陰線"),
                ],
                loc="upper right", fontsize=8, framealpha=0.7,
            )
        elif show_futures and futures_prices and any(not np.isnan(v) for v in futures_values):
            # Fallback to a line when only close prices are available
            ax2 = ax.twinx()
            # Keep the futures line behind the IV lines (see note above).
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            ax2.plot(
                x, futures_values,
                color="#66ff66", linewidth=1.5, linestyle="-",
                label="先物", marker=".", markersize=3, alpha=0.8,
            )
            ax2.set_ylabel("先物価格", color="#66ff66")
            ax2.tick_params(axis="y", labelcolor="#66ff66")
            ax2.legend(loc="upper right", fontsize=8, framealpha=0.7)

        # 最新の ATM IV（年率%）。先物σ（横線・現在値のσ）の 1σ に使う。
        # ATM 線が無いときは ATM ピン留めの値で代える。
        atm_now: float | None = None
        for src in (series.get(atm_label), pinned_series.get(atm_label)):
            for v in reversed(src or []):
                if not np.isnan(v):
                    atm_now = v
                    break
            if atm_now:
                break
        # 先物の現在値が 0σ（前日終値）から何σ離れているか（エントリー判定・
        # 株価チャットと同じ式: (現在値 − 前日終値) / (前日終値 × ATM日率IV)）。
        fut_now_sigma: float | None = None

        # Futures current-value: horizontal line + right-edge price tag on the
        # secondary axis (like 株価チャット's 現在値). Toggled by the checkbox.
        if ax2 is not None and self.current_price_check.isChecked():
            last_futures_price: float | None = None
            for d in reversed(date_labels):
                v = futures_prices.get(d)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    last_futures_price = v
                    break
            if last_futures_price is not None:
                ax2.axhline(
                    y=last_futures_price, color="#66ff66",
                    linestyle=(0, (4, 3)), linewidth=1.0, alpha=0.9, zorder=6,
                )
                # 札は先物目盛りの列（軸の外）。前日終値・σの札と同じ位置。
                ax2.annotate(
                    f"{last_futures_price:,.0f}",
                    xy=(1.0, last_futures_price),
                    xycoords=ax2.get_yaxis_transform(),
                    xytext=(3 + fut_axis_off, 0), textcoords="offset points",
                    color="black", fontsize=9, fontweight="bold",
                    va="center", ha="left", zorder=9,
                    annotation_clip=False,
                    bbox=dict(boxstyle="round,pad=0.18", fc="#66ff66",
                              ec="none", alpha=0.95),
                )
                # 現在値の札のすぐ上に σ（σ の文字は付けない）。＋は赤、−は水色。
                if self._fut_pre_close and atm_now:
                    daily_now: float = atm_now / 100.0 / (252 ** 0.5)
                    fut_now_sigma = (
                        (last_futures_price - self._fut_pre_close)
                        / (self._fut_pre_close * daily_now)
                    )
                    ax2.annotate(
                        f"{fut_now_sigma:+.2f}",
                        xy=(1.0, last_futures_price),
                        xycoords=ax2.get_yaxis_transform(),
                        xytext=(3 + fut_axis_off, 8), textcoords="offset points",
                        ha="left", va="bottom", fontsize=8, fontweight="bold",
                        color="#ff4b4b" if fut_now_sigma >= 0 else "#4bffff",
                        bbox=dict(boxstyle="square,pad=0.2", fc="#101418",
                                  ec="none"),
                        annotation_clip=False, zorder=7,
                    )

        # 先物の前日終値の横線（点数図の 0σ と同じ見た目: 黄の破線、値段は
        # 右の目盛り列に暗い地・黄色の字の札）。軸の外なら描かない。
        if ax2 is not None and self._fut_pre_close:
            pc: float = self._fut_pre_close
            f_lo, f_hi = ax2.get_ylim()
            if f_lo <= pc <= f_hi:
                ax2.axhline(
                    pc, color="#ffff00", linewidth=0.9, linestyle="--",
                    alpha=0.8, zorder=5,
                )
                ax2.annotate(
                    f"{pc:,.0f}",
                    xy=(1.0, pc), xycoords=ax2.get_yaxis_transform(),
                    xytext=(3 + fut_axis_off, 0), textcoords="offset points",
                    color="#ffff00", fontsize=8, va="center", ha="left",
                    bbox=dict(boxstyle="square,pad=0.2", fc="#101418", ec="none"),
                    annotation_clip=False, zorder=7,
                )

        # 先物σの横線（点数図と同じ: 前日終値 × (1 ± ATM日率IV × n)、上は赤・
        # 下は水色の破線）。ATM IV は最新の値。軸は広げず、収まる段だけ描く。
        if (ax2 is not None and self._fut_pre_close
                and self.fut_sigma_check.isChecked()):
            if atm_now:
                pc = self._fut_pre_close
                daily: float = atm_now / 100.0 / (252 ** 0.5)
                f_lo, f_hi = ax2.get_ylim()
                for mult in SIGMA_STEPS:
                    for sign, s_color in ((1.0, "#ff4b4b"), (-1.0, "#4bffff")):
                        price: float = pc * (1 + sign * daily * mult)
                        if not (f_lo <= price <= f_hi):
                            continue
                        ax2.axhline(
                            price, color=s_color, linewidth=0.9,
                            linestyle="--", alpha=0.8, zorder=5,
                        )
                        ax2.annotate(
                            f"{sign * mult:+.1f}σ",
                            xy=(0.0, price), xycoords=ax2.get_yaxis_transform(),
                            xytext=(4, 0), textcoords="offset points",
                            color=s_color, fontsize=8, va="center", ha="left",
                            zorder=7,
                        )
                        ax2.annotate(
                            f"{price:,.0f}",
                            xy=(1.0, price), xycoords=ax2.get_yaxis_transform(),
                            xytext=(3 + fut_axis_off, 0), textcoords="offset points",
                            color=s_color, fontsize=8, va="center", ha="left",
                            bbox=dict(boxstyle="square,pad=0.2", fc="#101418",
                                      ec="none"),
                            annotation_clip=False, zorder=7,
                        )
                ax2.set_ylim(f_lo, f_hi)    # σ線で軸を広げない

        n_dates: int = len(date_labels)

        # セッションの変わり目の縦線（日足ラベルには時刻が無いので出ない）。
        # 株価チャート・エントリー判定と同じ jpx_session_key で、立会開始を
        # 含む足の手前に引く。時刻を決め打ちしていたときは、1時間足の夜間
        # （17:00 の足）に 16:00 の足が無く、線が出ていなかった。
        night_idx: list[int] = []
        day_idx: list[int] = []
        prev_session_key: tuple | None = None
        for i, label_text in enumerate(date_labels):
            try:
                bucket_dt = datetime.strptime(label_text, "%Y-%m-%d %H:%M")
            except ValueError:
                continue
            session_key: tuple = jpx_session_key(bucket_dt)
            if prev_session_key is not None and session_key != prev_session_key:
                (day_idx if session_key[1] else night_idx).append(i)
            prev_session_key = session_key
        for target_ax in (ax, ax_skew):
            if target_ax is None:
                continue
            # 線は足の中心ではなく1本前との境目に引く（先物チャート・
            # 株価チャートと同じ）。線の右側が新しいセッション。
            for i in night_idx:
                target_ax.axvline(x=i - 0.5, color="#9aa0a6", linewidth=0.8,
                                  linestyle="-", alpha=0.45, zorder=0)
            # 日中（08:45）開始はエントリー判定と同じ見た目（濃いめのグレー破線）
            for i in day_idx:
                target_ax.axvline(x=i - 0.5, color="#646464", linewidth=0.9,
                                  linestyle="--", alpha=0.9, zorder=0.6)

        # ---- 週の変わり目の縦線（株価チャートの先物チャートと同じ）
        # ISO週が変わった最初の位置に白の実線。セッションの区切り（灰色の
        # 実線・破線）より明るくして、何週ぶん見ているかを数えられるように
        # する。ラベルは "YYYY-MM-DD" か "YYYY-MM-DD HH:MM"。
        week_idx: list[int] = []
        prev_week: tuple | None = None
        for i, label_text in enumerate(date_labels):
            try:
                day = datetime.strptime(label_text[:10], "%Y-%m-%d").date()
            except ValueError:
                continue
            week: tuple = day.isocalendar()[:2]
            if prev_week is not None and week != prev_week:
                week_idx.append(i)
            prev_week = week
        for target_ax in (ax, ax_skew):
            if target_ax is None:
                continue
            for i in week_idx:
                target_ax.axvline(x=i - 0.5, color="#ffffff", linewidth=1.6,
                                  linestyle="-", alpha=0.75, zorder=0.5)

        if night_idx:
            # Date labels at night-session boundaries (thin if too many).
            lstep: int = max(1, len(night_idx) // 15)
            sel = night_idx[::lstep]
            tick_positions = sel
            tick_labels: list[str] = [date_labels[i][5:] for i in sel]
        else:
            step: int = max(1, n_dates // 15)
            tick_positions = [i for i in range(0, n_dates, step)]
            tick_labels = [date_labels[i][5:] for i in range(0, n_dates, step)]

        month_text: str = self.month_combo.currentText()
        month_part: str = f"（限月{month_text}）" if month_text != "全て" else "（全限月）"
        title: str = (
            f"IV時系列 — {delta_selection}{month_part}"
            if delta_selection != "全デルタ" else f"IV時系列{month_part}"
        )
        ax.set_title(title, fontsize=11, pad=3)
        ax.set_ylabel("IV (年率%)")

        # IV目盛りを右側にも（左と同じ値。secondary_yaxis は ax の範囲に
        # 自動で追従する）。先物の価格軸はその外側へずらす。
        ax.secondary_yaxis("right")
        if ax_skew is not None:
            ax_skew.secondary_yaxis("right").tick_params(axis="y", labelsize=8)
        if ax2 is not None:
            ax2.spines["right"].set_position(("outward", fut_axis_off))

        # X-axis labels go on the bottom-most subplot only.
        if ax_skew is not None:
            bottom_ax = ax_skew
        else:
            bottom_ax = ax
        bottom_ax.set_xticks(tick_positions)
        bottom_ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
        bottom_ax.set_xlabel("")       # 「日付」は出さない（縦を広く使う）
        for upper_ax in (ax, ax_skew):
            if upper_ax is None or upper_ax is bottom_ax:
                continue
            upper_ax.set_xticks(tick_positions)
            upper_ax.tick_params(axis="x", labelbottom=False)
            upper_ax.set_xlabel("")

        # Setup cursor
        self._cursor_ax = ax
        self._cursor_ax_skew = ax_skew
        self._cursor_date_labels = date_labels
        self._cursor_series = {label: series[label] for label, _, _ in plot_targets}
        if level_values:
            self._cursor_series["ATM 面の上下"] = level_values
        self._cursor_series.update(vi_shown)
        self._cursor_skew_series = {
            label: skew_series[label]
            for label, _, _ in skew_targets
            if ax_skew is not None and label in skew_series
        }
        # Cursor label display order: Put → ATM → Call (unknown labels last).
        _cursor_order = {"Put Δ0.10": 0, "ATM (Δ0.50)": 1, "Call Δ0.10": 2}
        # ATM を隠しているときは、カーソルにも ATM（デルタ線・ピン留め）を出さない
        self._cursor_plot_targets = sorted(
            (t for t in plot_targets if show_atm or t[0] != atm_label),
            key=lambda t: _cursor_order.get(t[0], 99),
        )
        self._cursor_skew_targets = list(skew_targets) if ax_skew is not None else []
        self._cursor_pinned_series = (
            {label: pinned_series[label] for label in pinned_series}
            if show_pinned else {}
        )
        self._cursor_anchor_symbols = dict(anchor_symbols) if show_pinned else {}
        self._cursor_futures_values = futures_values

        self._cursor_vline = ax.axvline(x=0, color="#ffffff", linewidth=0.5, linestyle="--", alpha=0.5, visible=False)
        self._cursor_text = ax.text(
            0.02, 0.98, "",
            transform=ax.transAxes,
            fontsize=8,
            color="#ffffff",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#333333", ec="#888888", alpha=0.9),
        )
        self._cursor_text.set_visible(False)

        # Skew subplot cursor mirror
        self._cursor_vline_skew = None
        if ax_skew is not None:
            self._cursor_vline_skew = ax_skew.axvline(
                x=0, color="#ffffff", linewidth=0.5, linestyle="--", alpha=0.5, visible=False,
            )

        if self._cursor_cid:
            self.canvas.mpl_disconnect(self._cursor_cid)
        self._cursor_cid = self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        # 足の左右に隙間を作らない（最初の足・最後の足が軸に接する）
        if n_dates:
            ax.set_xlim(-0.5, n_dates - 0.5)

        # 余白は px で決める（ウィンドウ幅によらず、目盛りの分だけ）。
        #   左: IV目盛り＋「IV (年率%)」
        #   右: IV目盛りの列（IV の札＋差分）、先物があればその外に
        #       先物目盛り・札の列＋「先物価格」
        fig_w_px: float = max(self.fig.get_figwidth() * self.fig.dpi, 1.0)
        fig_h_px: float = max(self.fig.get_figheight() * self.fig.dpi, 1.0)
        pt_to_frac: float = self.fig.dpi / 72.0 / fig_w_px
        pt_to_hfrac: float = self.fig.dpi / 72.0 / fig_h_px
        # 上: タイトル1行だけ。下: 45°に傾けた日時の目盛りの高さだけ。
        top_pt: float = 18.0
        longest: int = max((len(t) for t in tick_labels), default=5)
        bottom_pt: float = 12.0 + longest * 8 * 0.62 * 0.71
        left_pt: float = 40.0
        right_pt: float = fut_axis_off + (60.0 if ax2 is not None else 2.0)
        self.fig.subplots_adjust(
            left=min(left_pt * pt_to_frac, 0.15),
            right=max(1.0 - right_pt * pt_to_frac, 0.75),
            top=max(1.0 - top_pt * pt_to_hfrac, 0.85),
            bottom=min(bottom_pt * pt_to_hfrac, 0.2), hspace=0.05,
        )

        # 先物 0.5σ の幅（σ横線1段の間隔）を、先物の値段と、IV軸での
        # 高さ（同じ縦の長さが IV で何ポイントか）で右上の先物の凡例に足す。
        #   先物: 前日終値 × ATM日率IV × 0.5
        #   IV  : その値段幅 × (IV軸の幅 / 先物軸の幅)
        if ax2 is not None and self._fut_pre_close and atm_now:
            half_sigma: float = (
                self._fut_pre_close * atm_now / 100.0 / (252 ** 0.5) * 0.5
            )
            f_lo, f_hi = ax2.get_ylim()
            i_lo, i_hi = ax.get_ylim()
            if f_hi > f_lo:
                iv_equiv: float = half_sigma * (i_hi - i_lo) / (f_hi - f_lo)
                handles: list = []
                labels: list[str] = []
                leg = ax2.get_legend()
                if leg is not None:
                    handles = list(
                        getattr(leg, "legend_handles", None)
                        or getattr(leg, "legendHandles", [])
                    )
                    labels = [t.get_text() for t in leg.get_texts()]
                # 記号なしの行（文字だけ）
                blank = Line2D([], [], linestyle="none", marker="none")
                handles += [blank, blank]
                labels += [
                    f"先物 0.5σ = {half_sigma:,.0f}",
                    f"≒ IV軸 {iv_equiv:.2f}",
                ]
                ax2.legend(
                    handles, labels, loc="upper right",
                    fontsize=8, framealpha=0.7,
                )

        # 札はレイアウト確定後に置く（画面上の間隔を px で決めるため）。
        # 先物の札は別の列（先物目盛りの列）なので避けなくてよい。
        self._draw_iv_axis_tags(ax, iv_axis_tags)
        self.canvas.draw()

    def _on_mouse_move(self, event) -> None:
        if event.inaxes is None or self._cursor_ax is None:
            if self._cursor_vline:
                self._cursor_vline.set_visible(False)
            if self._cursor_text:
                self._cursor_text.set_visible(False)
            if getattr(self, "_cursor_vline_skew", None):
                self._cursor_vline_skew.set_visible(False)
            self.canvas.draw_idle()
            return

        ix: int = int(round(event.xdata))
        if ix < 0 or ix >= len(self._cursor_date_labels):
            self._cursor_vline.set_visible(False)
            self._cursor_text.set_visible(False)
            if getattr(self, "_cursor_vline_skew", None):
                self._cursor_vline_skew.set_visible(False)
            self.canvas.draw_idle()
            return

        self._cursor_vline.set_xdata([ix])
        self._cursor_vline.set_visible(True)
        if getattr(self, "_cursor_vline_skew", None):
            self._cursor_vline_skew.set_xdata([ix])
            self._cursor_vline_skew.set_visible(True)

        date_str: str = self._cursor_date_labels[ix]
        lines: list[str] = [date_str]

        for label, _delta, color in self._cursor_plot_targets:
            values = self._cursor_series.get(label, [])
            if ix < len(values) and not np.isnan(values[ix]):
                short_label = label.split(" ")[0]
                lines.append(f"{short_label}: {values[ix]:.1f}%")

        level_vals = self._cursor_series.get("ATM 面の上下", [])
        if (
            self.level_check.isChecked()
            and ix < len(level_vals)
            and not np.isnan(level_vals[ix])
        ):
            lines.append(f"面の上下: {level_vals[ix]:.1f}%")

        for vi_label in ("日経VI", "VI 1限月"):
            vi_vals = self._cursor_series.get(vi_label, [])
            if ix < len(vi_vals) and not np.isnan(vi_vals[ix]):
                lines.append(f"{vi_label}: {vi_vals[ix]:.1f}")

        # Pinned (strike-anchored) IV values
        if getattr(self, "_cursor_pinned_series", None):
            anchor_syms = getattr(self, "_cursor_anchor_symbols", {})
            for label, _delta, color in self._cursor_plot_targets:
                pinned_vals = self._cursor_pinned_series.get(label, [])
                if ix < len(pinned_vals) and not np.isnan(pinned_vals[ix]):
                    short_label = label.split(" ")[0]
                    sym = anchor_syms.get(label, "")
                    strike_part = sym.split("-")[-1] if sym else ""
                    suffix = f"@K{strike_part}" if strike_part else ""
                    lines.append(f"{short_label}{suffix}: {pinned_vals[ix]:.1f}%")

        # Skew values when the skew subplot is enabled
        if getattr(self, "_cursor_skew_series", None):
            for label, _delta, color in getattr(self, "_cursor_skew_targets", []):
                skew_vals = self._cursor_skew_series.get(label, [])
                if ix < len(skew_vals) and not np.isnan(skew_vals[ix]):
                    short_label = label.split(" ")[0]
                    lines.append(f"{short_label}−ATM: {skew_vals[ix]:+.1f}%")

        if self._cursor_futures_values and ix < len(self._cursor_futures_values):
            fv = self._cursor_futures_values[ix]
            if not np.isnan(fv):
                lines.append(f"先物: {fv:.0f}")

        # Convert mouse pixel position to axes fraction to avoid twinx y-coordinate issue
        ax_frac = self._cursor_ax.transAxes.inverted().transform((event.x, event.y))
        self._cursor_text.set_position((ax_frac[0] + 0.02, ax_frac[1] + 0.02))
        self._cursor_text.set_text("\n".join(lines))
        self._cursor_text.set_visible(True)

        self.canvas.draw_idle()


def _point_segment_distance(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    """点と線分の距離（ピクセル）。範囲トレンド線の当たり判定に使う。"""
    dx: float = x1 - x0
    dy: float = y1 - y0
    if dx == 0 and dy == 0:
        return math.hypot(px - x0, py - y0)
    t: float = ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


# σラインの段。0.5σ刻みで、そのときのY軸に収まるものだけ描く（軸は広げない）。
SIGMA_STEPS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)

# 約定枚数（セッション累計）のバーの項目と、バケツの中でのキー。
# バケツにはその区間の最後の累計値を入れ、1本前との差でその足の枚数にする。
_VOLUME_FIELDS: tuple[tuple[str, str], ...] = (
    ("abv", "atm_buy_volume"), ("asv", "atm_sell_volume"),
    ("pbv", "eris_p_buy_volume"), ("psv", "eris_p_sell_volume"),
    ("cbv", "eris_c_buy_volume"), ("csv", "eris_c_sell_volume"),
)


class EntrySignalChart(QtWidgets.QWidget):
    """▲エントリー判定 - realtime grid of the 3-bar hold rule.

    One column per bar of the chosen 時間足, from the session start (or a
    start the user pins) to now:

      row 0   先物 OHLC
      row 1   ATM IV の「比較幅」前との差   (しきい値 +0.30)
      row 2   PUT  Δ0.1 同上（行使価格変更を除いた値） (+0.20)
      row 3   CALL Δ0.1 同上                            (+0.20)
      row 4   判定 ○/× と連続本数、▲ が出た列を強調

    The wings are roll-adjusted: eris_p_iv follows whichever strike is
    currently Δ0.1, so a 行使価格変更 steps the series by the skew difference
    between the two strikes (±1.0-1.9 IV pts on nk-2610) with no vol move
    behind it. The step is absorbed into an offset, the way a rolled futures
    contract is back-adjusted.
    """

    SETTING_FILENAME: str = "entry_signal_chart_setting.json"

    # パネルの高さの配り方。株価チャート（先物 / iv_item / 出来高）を動かした
    # 状態で測った 586 : 417 : 52 px から。先物の取り分だけを比で持ち、枚数は
    # ピクセルで止めるので、窓を縦に広げると先物とIVだけが伸びる。
    FUTURES_PANEL_SHARE: float = 586.0 / (586.0 + 417.0)
    VOLUME_PANEL_PX: float = 52.0
    # 先物 : 前日比IV の高さの比の選択肢。標準（上の比）から、IVを高く・
    # 先物を低くする向きに段階を用意する。（表示名, 先物の取り分）
    PANEL_RATIOS: list[tuple[str, float]] = [
        ("標準 58:42", FUTURES_PANEL_SHARE),
        ("50:50", 0.50),
        ("45:55", 0.45),
        ("40:60", 0.40),
        ("35:65", 0.35),
        ("30:70", 0.30),
    ]

    INTERVALS: list[tuple[str, int]] = [
        ("1m", 1), ("5m", 5), ("15m", 15), ("30m", 30),
        ("1h", 60), ("2h", 120), ("4h", 240)
    ]

    # 日足の区切り。株価チャートの BarGenerator に合わせて 15:45 の引けで
    # 確定し、その引けの日付を名乗る（夜間セッションは翌営業日のぶん）。
    DAILY_END_HOUR: int = 15
    DAILY_END_MINUTE: int = 45

    MAX_COLUMNS: int = 800

    # 「セッション開始」から何セッションぶん遡るかの選択肢。細かいところは
    # 1刻み、長く遡るところは粗く。2セッションで約1営業日。
    SESSION_COUNTS: tuple[int, ...] = (
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40, 50, 60, 70,
        80, 90
    )
    # 時間足を選んだときに自動で合わせるセッション数（無い時間足は変えない）
    SESSIONS_BY_INTERVAL: dict[str, int] = {
        "1m": 2, "5m": 3, "15m": 5, "30m": 10, "1h": 16
    }

    # Ticks arrive many times per second; the chart repaints at most this often.
    LIVE_REDRAW_MS: int = 1000

    signal_tick: QtCore.Signal = QtCore.Signal(Event)

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.portfolio_name: str = portfolio_name
        self.event_engine: EventEngine = option_engine.event_engine

        self.fig: Figure = Figure(figsize=(14, 8))
        self.canvas: FigureCanvas = FigureCanvas(self.fig)
        self._truncated: bool = False
        self._rows: list[dict] = []
        # The full evaluated history, including the rows before 開始 that the
        # lookback needs. _rows is the visible slice of it.
        self._all_rows: list[dict] = []
        self._tick_price: float = 0.0
        self._tick_dirty: bool = False
        self._cursor_lines: list = []
        # Horizontal half of the crosshair: one line + one value tag per value
        # panel, shown only in the panel the mouse is actually in.
        self._cursor_hlines: list = []
        self._cursor_tags: list = []
        self._cursor_ix: int = -1
        self._cursor_key: tuple = ()
        self._cursor_box = None
        # カーソルの最後の位置 (バー番号, y値, パネル番号)。図を作り直すと
        # カーソルの部品も新品になるので、これが無いとティック更新のたびに
        # カーソルが消える。描き直したあと同じ場所へ戻すために覚えておく。
        self._cursor_state: tuple[int, float, int] | None = None
        self._panels: list = []

        # 範囲トレンド（手動）。足が流れても位置がずれないよう、範囲は時刻で
        # 持つ。_range_geoms は右クリックで消すときの当たり判定用に、実際に
        # 引いた線の座標を覚えておくもの。
        self._range_trends: list[tuple[datetime, datetime]] = []
        self._range_pending: datetime | None = None
        self._range_geoms: list[tuple[int, list[tuple[float, float, float, float]]]] = []
        # Blitting: the cursor artists are `animated`, so a normal draw skips
        # them; we cache that clean canvas and repaint only the cursor on top.
        self._background = None

        # ピン留め線（固定行使価格）。IV時系列チャートと同じく、最新の足の
        # 行使価格（ATM / Δ0.1 / Δ0.15P/0.08C）に固定して、その銘柄のIVを追う。
        #   _pin_strikes : 系列 → 固定した行使価格（更新/読み直しで付け直す）
        #   _pin_iv      : 銘柄 → {15分足の開始時刻: IV(%)}（DBの15m足）
        #   _pin_times   : 銘柄 → 上の時刻を並べたもの（bisect 用）
        #   _pin_loaded  : 読み込んだ範囲のキー（限月, 銘柄, 開始）と最終時刻
        self._pin_strikes: dict[str, int] = {}
        self._pin_iv: dict[str, dict[datetime, float]] = {}
        self._pin_times: dict[str, list[datetime]] = {}
        self._pin_key: tuple | None = None
        self._pin_dt: datetime | None = None

        self.init_ui()
        self._load_settings()

    # ------------------------------------------------------------------ UI
    def init_ui(self) -> None:
        self.setWindowTitle("▲エントリー判定（リアルタイム）")
        self.resize(1280, 820)

        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        self.month_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for chain_symbol in sorted(portfolio.chains.keys()):
            # "nk-2610.JPX" -> "2610"
            parts: list[str] = chain_symbol.split(".")[0].split("-")
            if len(parts) >= 2:
                self.month_combo.addItem(parts[1])
        self.month_combo.currentTextChanged.connect(self.run_analysis)

        # Start of the window. Follows the running session unless pinned.
        self.start_edit: QtWidgets.QDateTimeEdit = QtWidgets.QDateTimeEdit()
        self.start_edit.setDisplayFormat("MM/dd HH:mm")
        self.start_edit.setCalendarPopup(True)
        self.start_edit.setFixedWidth(120)
        self.start_edit.dateTimeChanged.connect(self._on_start_changed)

        self.auto_start_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("セッション開始")
        self.auto_start_check.setChecked(True)
        self.auto_start_check.setToolTip(
            "ONの間は日中(08:45)/ナイト(17:00)セッションの開始時刻に自動で合わせます。\n"
            "OFFにすると開始時刻を手動で指定できます。"
        )
        self.auto_start_check.toggled.connect(self._on_auto_start_toggled)

        # 何セッションぶん表示するか。1 = 今のセッションだけ、2 = 1つ前から、…
        # 日中(08:45)と夜間(17:00)をそれぞれ1セッションと数え、土日・立会の
        # 無い日は飛ばす。
        self.session_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        # 幅は中身に合わせる（既定だと最初の表示で固まり「...」になる）。
        self.session_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.session_combo.setMinimumContentsLength(3)
        self.session_combo.setMinimumWidth(65)
        self.session_combo.view().setMinimumWidth(65)
        for count in self.SESSION_COUNTS:
            self.session_combo.addItem(str(count), count)
        self.session_combo.setCurrentText("10")
        self.session_combo.setToolTip(
            "「セッション開始」から何セッションぶん遡って表示するか。\n"
            "1 = 今のセッションだけ / 2 = 1つ前のセッションから。\n"
            "日中(08:45)と夜間(17:00)をそれぞれ1セッションと数えます。\n"
            "本数が増えるので、必要なら「最大」も合わせて増やしてください。"
        )
        self.session_combo.currentTextChanged.connect(self._on_session_count_changed)

        # End of the window. Follows the clock unless pinned, so a past
        # session can be replayed for 検証.
        self.end_edit: QtWidgets.QDateTimeEdit = QtWidgets.QDateTimeEdit()
        self.end_edit.setDisplayFormat("MM/dd HH:mm")
        self.end_edit.setCalendarPopup(True)
        self.end_edit.setFixedWidth(120)
        self.end_edit.setEnabled(False)
        self.end_edit.dateTimeChanged.connect(self._on_end_changed)

        self.now_end_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("現在")
        self.now_end_check.setChecked(True)
        self.now_end_check.setToolTip(
            "ONの間は現在時刻まで表示します。\n"
            "OFFにすると終了時刻を固定でき、過去セッションの検証に使えます。"
        )
        self.now_end_check.toggled.connect(self._on_now_end_toggled)

        self.interval_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        # 幅を札の長さに合わせる。既定のままだと「1m」に合わせて縮み、
        # 「30m」などが「...」に省略されてしまう（株価チャートと同じ設定）。
        self.interval_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.interval_combo.setMinimumContentsLength(4)
        self.interval_combo.setMinimumWidth(70)
        self.interval_combo.view().setMinimumWidth(70)
        for label, _minutes in self.INTERVALS:
            self.interval_combo.addItem(label)
        self.interval_combo.setCurrentText("30m")
        self.interval_combo.currentTextChanged.connect(self._on_interval_changed)

        # How many bars the grid may draw. 1m足 over a whole session needs a
        # few hundred; past that the columns stop being readable.
        self.max_bars_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.max_bars_spin.setRange(20, 1000)
        self.max_bars_spin.setSingleStep(20)
        self.max_bars_spin.setValue(self.MAX_COLUMNS)
        self.max_bars_spin.setSuffix("本")
        self.max_bars_spin.setFixedWidth(80)
        self.max_bars_spin.setToolTip(
            "表示する最大本数。超えた分は古い側から切り捨てます。\n"
            "1m足でセッション全体を見るときは 400〜600 程度にしてください。"
        )
        self.max_bars_spin.valueChanged.connect(self._redraw_only)

        # Which of the three series are drawn, and how solid their fills are.
        self.atm_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("ATM")
        # PUT / CALL は Δ0.1 の系列。隣に Δ0.15P/0.08C が並ぶので、どちらのデルタか
        # 札で分かるようにしておく（株価チャートの iv_item と同じ呼び方）。
        self.put_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Δ0.1PUT")
        self.call_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Δ0.1CALL")
        # Δ0.15P/0.08C: プットはΔ0.1より内側、コールはΔ0.1より外側。板が薄いぶん水準は高いが、両翼が揃って
        # 動いたときは本物のボラ需要が出ている合図になる。
        self.d002_put_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Δ0.15PUT")
        self.d002_call_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Δ0.08CALL")
        for box in (self.d002_put_check, self.d002_call_check):
            box.setToolTip(
                "Δ0.15P/0.08C の前日比IV（同一行使価格）。\n"
                "Δ0.1 よりさらに外側のウィング。水準が高く振れ幅も大きいので、\n"
                "出すとY軸がそちらに引っ張られます。"
            )
        # 面の上下だけ: 前日比IVから「滑り」を取り除いた、ボラ水準そのものの動き
        self.level_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("面")
        self.level_check.setToolTip(
            "ATMの面の上下（前日比IV − 滑り）。\n"
            "先物が動いてスマイル上を滑っただけの見かけの変化を除いた分で、\n"
            "プラスが続くなら今日そのものボラが買われています。"
        )
        # 基準日の取り方。株価チャートの iv_item と同じ考え方:
        #   ON  … 全バー共通で1本の引け（直近の引け）を0にする。セッションを
        #         またいで見たときに、そのままIV水準のトレンドになる。
        #   OFF … 各足をそれぞれの前日と比べる（毎セッション0から描き直し）。
        # 今のセッションだけを見ている間は、どちらも同じ値になる。
        self.fixed_ref_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("基準固定")
        self.fixed_ref_check.setChecked(False)
        self.fixed_ref_check.setToolTip(
            "ON : 全バーを同じ1本の引け（直近の引け）を0として描く。\n"
            "     株価チャートの「基準固定」と同じで、セッションをまたいだ\n"
            "     IV水準のトレンドがそのまま読めます。\n"
            "OFF: 各足をそれぞれの前日と比べる（セッションごとに0から）。\n"
            "※今のセッションだけ表示している間は、どちらも同じ値です。"
        )
        self.fixed_ref_check.toggled.connect(self._on_fixed_ref_toggled)

        # 手動の範囲トレンド線。株価チャートと同じ操作。
        self.range_trend_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("範囲トレンド")
        self.range_trend_check.setChecked(False)
        self.range_trend_check.setToolTip(
            "ONの間: 先物チャートで開始バー→終了バーをクリックすると、\n"
            "その範囲の高値どうし・安値どうしを結んだ線を引きます。\n"
            "引いた線を右クリックで削除（OFFでも削除はできます）。"
        )
        self.range_trend_check.toggled.connect(self._on_range_trend_toggled)

        # カーソル（十字線・値ラベル・情報ボックス）の表示切替。
        self.cursor_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("カーソル")
        self.cursor_check.setChecked(False)
        self.cursor_check.setToolTip(
            "マウス位置の十字線と値ラベルを表示します。\n"
            "OFFにすると線もラベルも出ません（株価チャートのカーソルと同じ）。"
        )
        self.cursor_check.toggled.connect(self._on_cursor_toggled)

        # 先物σ: 先物が 0σ（前日終値）から何σ離れているか。IVではないが、
        # 滑りはこれにほぼ比例するので、同じ物差しに並べて見比べられる。
        self.sigma_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("σ")
        self.sigma_check.setToolTip(
            "先物の現在値が 0σ（前日終値）から何σ離れているか。\n"
            "σ = (現在値 − 前日終値) / (前日終値 × ATM日率IV)。\n"
            "PUTの滑りはこのσにほぼ 1:1 で比例するので、PUT前日比が\n"
            "この棒より大きければ、滑りでは説明できない買いが入っています。"
        )

        # 日経VIの前日比（前日の引けのVIとの差、VIポイント）
        self.vi_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日経VI")
        self.vi_check.setToolTip(
            "日経VIの前日比（VIポイント）。基準は ATM などと同じ前日の引け\n"
            "（基準固定なら直近の引け）の時点の日経VI。"
        )
        # 1限月だけのVIの前日比。日経VI(30日)と並べて見る。
        self.vi_m1_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("VI 1限月")
        self.vi_m1_check.setToolTip(
            "1限月のオプションだけで計算したVI（先物分足の n225_vi_m1）の前日比\n"
            "（VIポイント）。基準の取り方は日経VI と同じ。\n"
            "限月が替わる所では値が飛びます。"
        )

        # 約定枚数パネル（買い手が攻めた枚数を上、売り手が攻めた枚数を下）
        self.volume_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("枚数")
        self.volume_check.setToolTip(
            "約定枚数を「買い手が攻めた分／売り手が攻めた分」に分けて表示。\n"
            "約定値がAskなら買い、Bidなら売りとして数えています（Lee-Ready）。\n"
            "面の上下と合わせて読むと、本物の買い需要か投げかが分かります。"
        )
        for box in (self.atm_check, self.put_check, self.call_check,
                    self.level_check, self.sigma_check, self.d002_put_check,
                    self.d002_call_check, self.volume_check, self.vi_check,
                    self.vi_m1_check):
            # 既定は Δ0.1 PUT/CALL・σ・枚数（使っている設定に合わせた）。
            # 初期値は必ず connect の前に入れる（接続後に変えると、
            # まだ揃っていないウィジェットを使って再描画が走る）。
            box.setChecked(box in (
                self.put_check, self.call_check, self.volume_check,
                self.sigma_check, self.vi_check, self.vi_m1_check,
            ))
            if box not in (self.sigma_check, self.d002_put_check,
                           self.d002_call_check, self.vi_check,
                           self.vi_m1_check):
                box.setToolTip("この系列の表示/非表示")
            box.toggled.connect(self._redraw_only)

        # 先物 : 前日比IV の高さの比。選ぶとその比で描き直す。
        self.panel_ratio_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for name, share in self.PANEL_RATIOS:
            self.panel_ratio_combo.addItem(name, share)
        self.panel_ratio_combo.setToolTip(
            "先物 : 前日比IV のパネルの高さの比。\n"
            "標準から、前日比IVを高く・先物を低くする向きに選べます。"
        )
        self.panel_ratio_combo.currentIndexChanged.connect(self._redraw_only)

        self.alpha_spin: QtWidgets.QDoubleSpinBox = QtWidgets.QDoubleSpinBox()
        self.alpha_spin.setRange(0.05, 1.00)
        self.alpha_spin.setSingleStep(0.05)
        self.alpha_spin.setDecimals(2)
        self.alpha_spin.setValue(0.45)
        self.alpha_spin.setFixedWidth(65)
        self.alpha_spin.setToolTip(
            "棒の塗りの不透明度。小さいほど透けて、重なった系列が見えます。\n"
            "1.00 にすると手前の系列で完全に隠れます。"
        )
        self.alpha_spin.valueChanged.connect(self._redraw_only)

        # 前日比IV を棒ではなく線で描く（IV時系列チャートと同じ見た目）
        self.line_mode_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("線")
        self.line_mode_check.setChecked(True)
        self.line_mode_check.setToolTip(
            "前日比IVを線で描きます（IV時系列チャートと同じ）。\n"
            "OFF にすると棒で描きます。行使価格が入れ替わった足は、\n"
            "線では白抜きの丸、棒では破線の枠で示します。"
        )
        self.line_mode_check.toggled.connect(self._redraw_only)

        # デルタ線（Δで選び直す行使価格）とピン留め線（固定行使価格）の
        # 表示切替。どの系列（ATM / PUT / CALL / Δ0.15P/0.08C）を出すかは上の
        # 系列のチェックに従い、こちらは「どちらの線で出すか」を選ぶ。
        self.delta_lines_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("デルタ線")
        self.delta_lines_check.setChecked(False)
        self.delta_lines_check.setToolTip(
            "ATM / Δ0.1 / Δ0.15P/0.08C のデルタ線（足ごとにその時のΔで行使価格を\n"
            "選び直す線）の表示/非表示。ピン留め線だけ見たいときにOFF。"
        )
        self.delta_lines_check.toggled.connect(self._redraw_only)

        self.pinned_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("ピン留め")
        self.pinned_check.setChecked(True)
        self.pinned_check.setToolTip(
            "ピン留め線（固定行使価格）。IV時系列チャートと同じく、最新の足の\n"
            "ATM / Δ0.1 / Δ0.15P/0.08C の行使価格に固定し、その銘柄の前日比IVを追います\n"
            "（破線＋×）。過去の値はDBの15分足（銘柄別）、最後の点はティックで\n"
            "OptionMasterのチェーンから更新します。「更新」で行使価格を付け直します。\n"
            "※15分足より細かい時間足では、その足を含む15分足の値を使います。"
        )
        self.pinned_check.toggled.connect(self._on_pinned_toggled)

        # Tick更新 is the only automatic refresh: the chart follows the tick
        # stream, so there is no periodic DB reload to configure. 更新 reloads
        # from the database on demand.
        self.tick_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Tick更新")
        self.tick_check.setChecked(True)
        self.tick_check.setToolTip(
            "ティックが来るたびに、形成中の足だけをライブ値で描き直します。\n"
            "先物値はティック、ATM/PUT/CALLのIVはOptionMasterのチェーンから直接読むので\n"
            "DBは読みません。描画は最大1秒に1回にまとめます。\n"
            "DBから読み直すときは「更新」を押してください。"
        )
        self.tick_check.toggled.connect(self._on_tick_toggled)

        # Coalescing timer: ticks only set a flag, this repaints at most 1/s.
        self._live_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._live_timer.timeout.connect(self._live_refresh)

        self.signal_tick.connect(self._process_tick_event)
        self.event_engine.register(EVENT_TICK, self.signal_tick.emit)

        button: QtWidgets.QPushButton = QtWidgets.QPushButton("更新")
        button.clicked.connect(self.run_analysis)

        self.status_label: QtWidgets.QLabel = QtWidgets.QLabel("最終更新: ---")

        hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox.addWidget(QtWidgets.QLabel("限月"))
        hbox.addWidget(self.month_combo)
        hbox.addWidget(QtWidgets.QLabel("開始"))
        hbox.addWidget(self.start_edit)
        hbox.addWidget(self.auto_start_check)
        hbox.addWidget(self.session_combo)
        hbox.addWidget(QtWidgets.QLabel("ｾｯｼｮﾝ"))
        hbox.addWidget(QtWidgets.QLabel("終了"))
        hbox.addWidget(self.end_edit)
        hbox.addWidget(self.now_end_check)
        hbox.addWidget(QtWidgets.QLabel("時間足"))
        hbox.addWidget(self.interval_combo)
        hbox.addWidget(QtWidgets.QLabel("最大"))
        hbox.addWidget(self.max_bars_spin)
        hbox.addWidget(QtWidgets.QLabel("表示"))
        hbox.addWidget(self.atm_check)
        hbox.addWidget(self.put_check)
        hbox.addWidget(self.call_check)
        hbox.addWidget(self.level_check)
        hbox.addWidget(self.sigma_check)
        hbox.addWidget(self.vi_check)
        hbox.addWidget(self.vi_m1_check)
        hbox.addWidget(self.d002_put_check)
        hbox.addWidget(self.d002_call_check)
        hbox.addWidget(self.volume_check)
        hbox.addWidget(QtWidgets.QLabel("高さ"))
        hbox.addWidget(self.panel_ratio_combo)
        hbox.addWidget(self.delta_lines_check)
        hbox.addWidget(self.pinned_check)
        hbox.addWidget(self.cursor_check)
        hbox.addWidget(self.range_trend_check)
        hbox.addWidget(self.line_mode_check)
        hbox.addWidget(QtWidgets.QLabel("透明度"))
        hbox.addWidget(self.alpha_spin)
        hbox.addStretch()
        hbox.addWidget(self.tick_check)
        hbox.addWidget(button)
        hbox.addWidget(self.status_label)
        # よく切り替えるので右端（Y軸の上）に置く
        hbox.addWidget(self.fixed_ref_check)

        # Values under the mouse, so a bar can be read without counting columns.
        self.cursor_label: QtWidgets.QLabel = QtWidgets.QLabel(
            "カーソルを合わせると、その足の値を表示します"
        )
        self.cursor_label.setFont(QtGui.QFont("Consolas", 10))
        self.cursor_label.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )

        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addLayout(hbox)
        vbox.addWidget(self.canvas, 1)
        vbox.addWidget(self.cursor_label)
        self.setLayout(vbox)

        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("axes_leave_event", self._on_mouse_leave)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.canvas.mpl_connect("draw_event", self._on_draw)

        self._sync_start_edit()
        self._sync_end_edit()

    def _save_settings(self) -> None:
        data: dict = {
            "window_width": self.width(),
            "window_height": self.height(),
            "month": self.month_combo.currentText(),
            "interval": self.interval_combo.currentText(),
            "max_bars": self.max_bars_spin.value(),
            "fill_alpha": self.alpha_spin.value(),
            "iv_line_mode": self.line_mode_check.isChecked(),
            "show_atm": self.atm_check.isChecked(),
            "show_put": self.put_check.isChecked(),
            "show_call": self.call_check.isChecked(),
            "show_level": self.level_check.isChecked(),
            "show_sigma": self.sigma_check.isChecked(),
            "show_vi": self.vi_check.isChecked(),
            "show_vi_m1": self.vi_m1_check.isChecked(),
            "show_d002_put": self.d002_put_check.isChecked(),
            "show_d002_call": self.d002_call_check.isChecked(),
            "show_volume": self.volume_check.isChecked(),
            "panel_ratio": self.panel_ratio_combo.currentText(),
            "show_delta_lines": self.delta_lines_check.isChecked(),
            "show_pinned": self.pinned_check.isChecked(),
            "fixed_reference": self.fixed_ref_check.isChecked(),
            "show_cursor": self.cursor_check.isChecked(),
            "range_trends": [
                [start.isoformat(), end.isoformat()]
                for start, end in self._range_trends
            ],
            "auto_start": self.auto_start_check.isChecked(),
            "session_count": self.session_count(),
            "now_end": self.now_end_check.isChecked(),
            "tick_update": self.tick_check.isChecked(),
        }
        save_json(self.SETTING_FILENAME, data)

    def _load_settings(self) -> None:
        data: dict = load_json(self.SETTING_FILENAME)
        if not data:
            return
        win_w: int = data.get("window_width", 0)
        win_h: int = data.get("window_height", 0)
        if win_w > 0 and win_h > 0:
            self.resize(win_w, win_h)
        month: str = data.get("month", "")
        if month and self.month_combo.findText(month) >= 0:
            self.month_combo.setCurrentText(month)
        self.interval_combo.setCurrentText(data.get("interval", "30m"))
        self.max_bars_spin.setValue(data.get("max_bars", self.MAX_COLUMNS))
        self.alpha_spin.setValue(data.get("fill_alpha", 0.45))
        self.line_mode_check.blockSignals(True)
        self.line_mode_check.setChecked(data.get("iv_line_mode", True))
        self.line_mode_check.blockSignals(False)
        self.atm_check.setChecked(data.get("show_atm", False))
        self.put_check.setChecked(data.get("show_put", True))
        self.call_check.setChecked(data.get("show_call", True))
        self.level_check.setChecked(data.get("show_level", False))
        self.sigma_check.setChecked(data.get("show_sigma", True))
        self.vi_check.setChecked(data.get("show_vi", True))
        self.vi_m1_check.setChecked(data.get("show_vi_m1", True))
        self.d002_put_check.setChecked(data.get("show_d002_put", False))
        self.d002_call_check.setChecked(data.get("show_d002_call", False))
        self.volume_check.setChecked(data.get("show_volume", True))
        ratio_index: int = self.panel_ratio_combo.findText(data.get("panel_ratio", ""))
        if ratio_index >= 0:
            self.panel_ratio_combo.blockSignals(True)
            self.panel_ratio_combo.setCurrentIndex(ratio_index)
            self.panel_ratio_combo.blockSignals(False)
        # 表示時（showEvent）に読み込むので、ここでは信号を止めて切替だけ。
        for box, key, default in (
            (self.delta_lines_check, "show_delta_lines", False),
            (self.pinned_check, "show_pinned", True),
        ):
            box.blockSignals(True)
            box.setChecked(data.get(key, default))
            box.blockSignals(False)
        self.fixed_ref_check.setChecked(data.get("fixed_reference", False))
        self.cursor_check.setChecked(data.get("show_cursor", False))
        self._range_trends = []
        for pair in data.get("range_trends", []):
            try:
                start, end = (datetime.fromisoformat(value) for value in pair)
            except (TypeError, ValueError):
                continue
            self._range_trends.append((start, end))
        self.auto_start_check.setChecked(data.get("auto_start", True))
        saved_sessions: int = data.get("session_count", self.session_count())
        if self.session_combo.findText(str(saved_sessions)) < 0:
            # 以前の入力欄では一覧に無い数も選べた。近い方に寄せる。
            saved_sessions = min(
                self.SESSION_COUNTS, key=lambda c: abs(c - saved_sessions)
            )
        self.session_combo.setCurrentText(str(saved_sessions))
        self.now_end_check.setChecked(data.get("now_end", True))
        self.tick_check.setChecked(data.get("tick_update", True))

    # -------------------------------------------------------------- timing
    @staticmethod
    def _session_start(now: datetime) -> datetime:
        """Start of the session `now` belongs to: 08:45 day / 17:00 night."""
        day_open: datetime = now.replace(hour=8, minute=45, second=0, microsecond=0)
        night_open: datetime = now.replace(hour=17, minute=0, second=0, microsecond=0)
        if now >= night_open:
            return night_open
        if now >= day_open:
            return day_open
        # before 08:45 — still in the night session that began yesterday 17:00
        return night_open - timedelta(days=1)

    def _is_trading_day(self, day: datetime) -> bool:
        """その日に立会があったか。

        土日は常に除外。OptionMaster が先物1分足から作った立会日の集合が
        あれば、祝日もそれで除ける（集合が届いていない古い日付は、判断
        材料が無いので立会ありとして扱う）。
        """
        if day.weekday() >= 5:
            return False
        prev_day_option = getattr(self.option_engine, "prev_day_option", None)
        dates = getattr(prev_day_option, "trading_dates", None)
        if dates and day.date() >= min(dates):
            return day.date() in dates
        return True

    def _previous_session_start(self, start: datetime) -> datetime:
        """1つ前のセッションの開始時刻。

        夜間(17:00)の1つ前は同じ日の日中(08:45)、日中(08:45)の1つ前は前営業日
        の夜間(17:00)。前営業日は土日と立会の無い日を飛ばす。
        """
        if start.hour >= 17:
            return start.replace(hour=8, minute=45)

        day: datetime = start - timedelta(days=1)
        for _ in range(14):             # 連休でも十分届く範囲で打ち切る
            if self._is_trading_day(day):
                break
            day -= timedelta(days=1)
        return day.replace(hour=17, minute=0, second=0, microsecond=0)

    def _auto_start_datetime(self) -> datetime:
        """「セッション開始」が指す時刻（指定セッション数だけ遡ったもの）。"""
        start: datetime = self._session_start(datetime.now(DB_TZ))
        for _ in range(self.session_count() - 1):
            start = self._previous_session_start(start)
        return start

    def session_count(self) -> int:
        """遡るセッション数。選べない値が入っていても落ちないようにする。"""
        try:
            return int(self.session_combo.currentText())
        except (TypeError, ValueError):
            return 1

    def _on_interval_changed(self, label: str) -> None:
        """時間足が変わったら、決まったセッション数に合わせて読み込む。"""
        count: int | None = self.SESSIONS_BY_INTERVAL.get(label)
        if count is not None:
            # 読み込みは下の1回だけにする
            self.session_combo.blockSignals(True)
            self.session_combo.setCurrentText(str(count))
            self.session_combo.blockSignals(False)
            self._sync_start_edit()
        self.run_analysis()

    def _on_session_count_changed(self, _value: str) -> None:
        """遡るセッション数が変わったら、開始時刻を引き直して読み込む。"""
        if not self.auto_start_check.isChecked():
            return
        self._sync_start_edit()
        self.run_analysis()

    def _sync_start_edit(self) -> None:
        """Point the start field at the running session (auto mode only)."""
        if not self.auto_start_check.isChecked():
            return
        start: datetime = self._auto_start_datetime()
        self.start_edit.blockSignals(True)
        self.start_edit.setDateTime(QtCore.QDateTime(
            QtCore.QDate(start.year, start.month, start.day),
            QtCore.QTime(start.hour, start.minute)
        ))
        self.start_edit.blockSignals(False)
        self.start_edit.setEnabled(False)

    def _on_auto_start_toggled(self, checked: bool) -> None:
        self.start_edit.setEnabled(not checked)
        if checked:
            self._sync_start_edit()
        self.run_analysis()

    def _on_start_changed(self, *_args) -> None:
        if not self.auto_start_check.isChecked():
            self.run_analysis()

    def _sync_end_edit(self) -> None:
        """Point the end field at the clock (現在 mode only)."""
        if not self.now_end_check.isChecked():
            return
        now: datetime = datetime.now(DB_TZ)
        self.end_edit.blockSignals(True)
        self.end_edit.setDateTime(QtCore.QDateTime(
            QtCore.QDate(now.year, now.month, now.day),
            QtCore.QTime(now.hour, now.minute)
        ))
        self.end_edit.blockSignals(False)
        self.end_edit.setEnabled(False)

    def _on_now_end_toggled(self, checked: bool) -> None:
        self.end_edit.setEnabled(not checked)
        if checked:
            self._sync_end_edit()
        self.run_analysis()

    def _on_end_changed(self, *_args) -> None:
        if not self.now_end_check.isChecked():
            self.run_analysis()

    def _on_tick_toggled(self, checked: bool) -> None:
        if checked and self.isVisible():
            self._live_timer.start(self.LIVE_REDRAW_MS)
        else:
            self._live_timer.stop()

    def _process_tick_event(self, event: Event) -> None:
        """Remember the newest futures print; the repaint is coalesced."""
        if not self.tick_check.isChecked() or not self.isVisible():
            return
        if not self.now_end_check.isChecked():
            return                      # a pinned 終了 is a static window
        tick = event.data
        if tick.vt_symbol != f"nk-{self.month_combo.currentText()}.JPX":
            return
        # 休場中（06:00〜08:45、15:45〜17:00、週末、祝日の休場モード）にも
        # スナップショットのティックは届く。それで新しい足を作らない
        # （株価チャットと同じ判定）。
        if not self._market_open():
            return
        price: float = tick.last_price or 0.0
        if not price:
            return
        self._tick_price = price
        self._tick_dirty = True

    def _market_open(self) -> bool:
        """立会中か。時刻（jpx_market_open）と、KBSゲートウェイの休場モード
        （祝日など。株価チャット・データ記録と同じ判定）の両方を見る。"""
        main_engine = getattr(self.option_engine, "main_engine", None)
        gateway = main_engine.get_gateway("KBS") if main_engine else None
        if gateway is not None and getattr(gateway, "market_closed_mode", False):
            return False
        return jpx_market_open(datetime.now())

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._sync_start_edit()
        self._sync_end_edit()
        if self.tick_check.isChecked():
            self._live_timer.start(self.LIVE_REDRAW_MS)
        self.run_analysis()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._live_timer.stop()
        self._save_settings()
        super().closeEvent(event)

    # ---------------------------------------------------------------- data
    def _interval_minutes(self) -> int:
        label: str = self.interval_combo.currentText()
        for name, minutes in self.INTERVALS:
            if name == label:
                return minutes
        return 10

    @classmethod
    def bucket_floor(cls, dt: datetime, minutes: int) -> datetime:
        """その時刻が入る足の開始時刻。

        株価チャートの BarGenerator と同じ切り方にして、同じ時間足なら
        同じ足になるようにする。
          分足   : minute - minute % 幅（時間はそのまま）
          時間足 : hour - hour % 幅、分は0
          日足   : 15:45 の引けで確定。引けを過ぎた足は次の営業日のぶん。
        """
        if minutes < 60:
            return dt.replace(
                minute=dt.minute - dt.minute % minutes, second=0, microsecond=0
            )
        if minutes < 24 * 60:
            hours: int = minutes // 60
            return dt.replace(
                hour=dt.hour - dt.hour % hours, minute=0, second=0, microsecond=0
            )

        after_close: bool = (
            dt.hour > cls.DAILY_END_HOUR
            or (dt.hour == cls.DAILY_END_HOUR and dt.minute > cls.DAILY_END_MINUTE)
        )
        day: datetime = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        if after_close:
            day += timedelta(days=1)
        # 金曜夜間は土日をまたいで月曜の引けで確定するので、土日に落ちた
        # 場合は次の営業日へ送る（土曜未明の足もここで月曜になる）。
        while day.weekday() >= 5:
            day += timedelta(days=1)
        return day

    def _start_datetime(self) -> datetime:
        qdt: QtCore.QDateTime = self.start_edit.dateTime()
        py: datetime = qdt.toPython() if hasattr(qdt, "toPython") else qdt.toPyDateTime()
        return py.replace(tzinfo=DB_TZ)

    def _end_datetime(self) -> datetime:
        """End of the window: the clock, or the pinned 終了 for 検証."""
        if self.now_end_check.isChecked():
            return datetime.now(DB_TZ)
        qdt: QtCore.QDateTime = self.end_edit.dateTime()
        py: datetime = qdt.toPython() if hasattr(qdt, "toPython") else qdt.toPyDateTime()
        end: datetime = py.replace(tzinfo=DB_TZ)
        start: datetime = self._start_datetime()
        if end <= start:
            end = start + timedelta(minutes=self._interval_minutes())
        return end

    def build_buckets(self) -> list[dict]:
        """Aggregate the futures minute bars into `時間足` buckets.

        Loads from (start − 比較幅) so the first displayed bar already has a
        comparison point. Each bucket keeps OHLC plus the last non-zero IV
        snapshot and the Δ0.1 strikes recorded on the minute bars.
        """
        month: str = self.month_combo.currentText()
        if not month:
            return []

        minutes: int = self._interval_minutes()
        start: datetime = self._start_datetime()
        end: datetime = self._end_datetime()
        query_start: datetime = start - timedelta(minutes=minutes)

        database: BaseDatabase = get_database()
        bars: list[BarData] = database.load_bar_data(
            symbol=f"nk-{month}", exchange=Exchange.JPX,
            interval=Interval.MINUTE, start=query_start, end=end,
        )
        if not bars:
            return []

        buckets: dict[datetime, dict] = {}
        for bar in bars:
            floor: datetime = self.bucket_floor(bar.datetime, minutes)
            b = buckets.get(floor)
            if b is None:
                buckets[floor] = b = {
                    "dt": floor,
                    "open": bar.open_price, "high": bar.high_price,
                    "low": bar.low_price, "close": bar.close_price,
                    "atm": 0.0, "put": 0.0, "call": 0.0, "lvl": 0.0,
                    "vi": 0.0, "vi_m1": 0.0,
                    "p2": 0.0, "c2": 0.0, "p2s": 0, "c2s": 0,
                    "pc": bar.pre_close, "ps": 0, "cs": 0,
                    **{key: None for key, _field in _VOLUME_FIELDS},
                }
            else:
                b["high"] = max(b["high"], bar.high_price)
                b["low"] = min(b["low"], bar.low_price)
                b["close"] = bar.close_price
            # last non-zero snapshot inside the bucket
            if bar.pre_close:
                b["pc"] = bar.pre_close
            for key, field in _VOLUME_FIELDS:
                value = getattr(bar, field, None)
                if value is not None:
                    b[key] = value
            if bar.atm_iv:
                b["atm"] = bar.atm_iv * 100
            if getattr(bar, "atm_level_iv", 0):
                b["lvl"] = bar.atm_level_iv * 100
            if getattr(bar, "n225_vi", 0):
                b["vi"] = bar.n225_vi           # 既に % 単位
            if getattr(bar, "n225_vi_m1", 0):
                b["vi_m1"] = bar.n225_vi_m1
            if bar.eris_p_iv:
                b["put"] = bar.eris_p_iv * 100
            if bar.eris_c_iv:
                b["call"] = bar.eris_c_iv * 100
            if bar.eris_p_strike:
                b["ps"] = int(bar.eris_p_strike)
            if bar.eris_c_strike:
                b["cs"] = int(bar.eris_c_strike)
            if getattr(bar, "delta002_p_iv", 0):
                b["p2"] = bar.delta002_p_iv * 100
            if getattr(bar, "delta002_c_iv", 0):
                b["c2"] = bar.delta002_c_iv * 100
            if getattr(bar, "delta002_p_strike", 0):
                b["p2s"] = int(bar.delta002_p_strike)
            if getattr(bar, "delta002_c_strike", 0):
                b["c2s"] = int(bar.delta002_c_strike)

        rows: list[dict] = [buckets[k] for k in sorted(buckets) if buckets[k]["atm"]]

        for i, r in enumerate(rows):
            # Mark 行使価格変更 only; no back-adjustment is needed because the
            # comparison is strike-for-strike against the previous day.
            prev = rows[i - 1] if i else None
            r["roll"] = bool(
                prev and (
                    (r["ps"] and prev["ps"] and r["ps"] != prev["ps"])
                    or (r["cs"] and prev["cs"] and r["cs"] != prev["cs"])
                )
            )
            self.apply_prev_day_diff(r)
            self.apply_volume_delta(r, prev)

        return rows

    @staticmethod
    def futures_sigma(r: dict) -> float | None:
        """先物の現在値が 0σ（前日終値）から何σ離れているか。

        株価チャートの先物パネルのσのはしごと同じ式:
        σ = (現在値 − 前日終値) / (前日終値 × ATM日率IV)、
        ATM日率IV = ATM IV(%) / 100 / √252。基準が無い足では None。
        """
        base: float = r.get("pc") or 0.0
        daily: float = (r.get("atm") or 0.0) / 100.0 / (252 ** 0.5)
        if base <= 0 or daily <= 0:
            return None
        return (r["close"] - base) / (base * daily)

    @staticmethod
    def _range_trend_lines(rows: list[dict], start: int, end: int):
        """範囲の高値/安値から、上下2本の直線を返す（株価チャートと同じ作り）。

        範囲内のスイング高値/安値を2つ選び、その2点を通る直線を範囲の端まで
        延ばす。スイングが2つ無いときは、単純に一番高い/安い2本を使う。
        """
        if end - start < 2:
            return None

        look: int = 3
        highs: list[tuple[int, float]] = []
        lows: list[tuple[int, float]] = []
        for i in range(max(start, look), min(end, len(rows) - look - 1) + 1):
            window = rows[i - look: i + look + 1]
            high: float = rows[i]["high"]
            low: float = rows[i]["low"]
            if (
                high == max(r["high"] for r in window)
                and sum(1 for r in window if r["high"] == high) == 1
            ):
                highs.append((i, high))
            if (
                low == min(r["low"] for r in window)
                and sum(1 for r in window if r["low"] == low) == 1
            ):
                lows.append((i, low))

        def build(pivots: list[tuple[int, float]], use_high: bool):
            if len(pivots) >= 2:
                ordered = sorted(pivots, key=lambda t: t[1], reverse=use_high)
                (xa, ya), (xb, yb) = ordered[0], ordered[1]
            else:
                key = "high" if use_high else "low"
                ranked = sorted(
                    range(start, end + 1),
                    key=lambda i: rows[i][key], reverse=use_high,
                )
                if len(ranked) < 2:
                    return None
                xa, xb = ranked[0], ranked[1]
                ya, yb = rows[xa][key], rows[xb][key]
            if xa == xb:
                return None
            slope: float = (yb - ya) / (xb - xa)
            return (
                float(start), ya + slope * (start - xa),
                float(end), ya + slope * (end - xa),
            )

        return build(highs, True), build(lows, False)

    @staticmethod
    def apply_volume_delta(r: dict, prev: dict | None) -> None:
        """累計の売買枚数を、その足の中で約定した枚数に直す。

        記録しているのはセッション累計なので、1本前との差がその足の枚数に
        なる。アプリを起動し直すと累計が0からになるため、差が負になった本は
        値なし扱いにする（1本だけ抜けるが、嘘の枚数を出すよりよい）。
        """
        for key, _field in _VOLUME_FIELDS:
            current = r.get(key)
            before = prev.get(key) if prev else None
            if current is None or before is None or current < before:
                r["v_" + key] = None
            else:
                r["v_" + key] = current - before

    def _vi_at(self, ref_dt: datetime) -> tuple[float | None, float | None]:
        """ref_dt 時点（以前で最後）の（日経VI, VI 1限月）。先物の分足に記録した
        n225_vi / n225_vi_m1 から読む。基準の時刻は日に1つなので、読んだ値は
        覚えておく。"""
        cache: dict = self.__dict__.setdefault("_vi_ref_cache", {})
        if ref_dt in cache:
            return cache[ref_dt]
        month: str = self.month_combo.currentText()
        vi: float | None = None
        vi_m1: float | None = None
        if month:
            bars: list[BarData] = get_database().load_bar_data(
                symbol=f"nk-{month}", exchange=Exchange.JPX,
                interval=Interval.MINUTE,
                start=ref_dt - timedelta(days=4), end=ref_dt,
            )
            for bar in reversed(bars):
                if bar.datetime > ref_dt:
                    continue
                if vi is None:
                    vi = getattr(bar, "n225_vi", 0) or None
                if vi_m1 is None:
                    vi_m1 = getattr(bar, "n225_vi_m1", 0) or None
                if vi is not None and vi_m1 is not None:
                    break
        cache[ref_dt] = (vi, vi_m1)
        return vi, vi_m1

    def apply_prev_day_diff(self, r: dict) -> None:
        """Attach 前日比 for ATM / Δ0.1 Put / Δ0.1 Call to one bucket.

        Same definition as 株価チャート's iv_item: today's IV minus the
        previous session's IV **of the same strike** (OptionPrevIvType.
        SAME_STRIKE), in IV points. ATM uses the 1,000-yen rounded futures
        price as its strike, exactly as iv_item does.

        基準固定がONなら、どの足も「現時点から見た直近の引け」1本を0にする
        （株価チャートの基準固定と同じ）。OFFなら各足がそれぞれの前日を見る。
        """
        # σは前日のIVを要らない（足の中だけで出せる）ので、先に入れておく。
        r["d_sigma"] = self.futures_sigma(r)
        # 前日比IVのパネルに描く高さ。σの値そのものではなく、σ × IVの1σ
        # （ATM IV / √252、σ帯と同じ）にする。こうすると先物 −1.0σ が
        # IVの −1.0σ帯の上に乗る。式を約分すると先物の前日比(%)になる。
        pc: float = r.get("pc") or 0.0
        r["d_sigma_y"] = (
            (r["close"] - pc) / pc * 100.0
            if pc > 0 and r["d_sigma"] is not None else None
        )

        month: str = self.month_combo.currentText()
        r["d_atm"] = r["d_put"] = r["d_call"] = r["d_level"] = None
        r["d_p2"] = r["d_c2"] = None
        r["d_vi"] = r["d_vi_m1"] = None
        if not month:
            return

        atm_strike: int = int(round(r["close"] / 1000) * 1000)
        r["as"] = atm_strike            # カーソル情報で出すので残す
        reference_dt: datetime = (
            datetime.now(DB_TZ) if self.fixed_ref_check.isChecked() else r["dt"]
        )
        try:
            p_prev, c_prev, a_prev = self.option_engine.get_prev_day_option_iv(
                f"nk-{month}", OptionPrevIvType.SAME_STRIKE,
                r["ps"], r["cs"], atm_strike, reference_dt,
            )
        except Exception:
            return

        # この足が0の基準にしている日足スナップショットの時刻。基準固定がOFFのときは
        # これが17:00で入れ替わり、その足で棒が0から描き直される。
        prev_day_option = getattr(self.option_engine, "prev_day_option", None)
        r["ref"] = (
            prev_day_option.get_prev_day_datetime(reference_dt)
            if prev_day_option is not None else None
        )
        # 基準固定とは関係なく、その足が本来くらべる引け。区切り線を引く
        # 位置（毎日17:00）を出すのに使う。
        r["own_ref"] = (
            r["ref"] if not self.fixed_ref_check.isChecked()
            else prev_day_option.get_prev_day_datetime(r["dt"])
            if prev_day_option is not None else None
        )

        # 日経VI・VI 1限月: その基準（前日の引けの日足スナップショット）時点の
        # 値との差
        ref_vi, ref_vi_m1 = self._vi_at(r["ref"]) if r.get("ref") else (None, None)
        if r.get("vi") and ref_vi:
            r["d_vi"] = r["vi"] - ref_vi
        if r.get("vi_m1") and ref_vi_m1:
            r["d_vi_m1"] = r["vi_m1"] - ref_vi_m1

        if r["atm"] and a_prev:
            r["d_atm"] = r["atm"] - a_prev * 100
        # 面の上下: 同じモネネスで測り直した今日のIV − 前日同一行使価格IV。
        # 引く相手はATMと同じ前日IVなので、d_atm との差がそのまま「滑り」。
        if r.get("lvl") and a_prev:
            r["d_level"] = r["lvl"] - a_prev * 100
        if r["put"] and p_prev:
            r["d_put"] = r["put"] - p_prev * 100
        if r["call"] and c_prev:
            r["d_call"] = r["call"] - c_prev * 100

        # Δ0.15P/0.08C は行使価格が別なので、その行使価格で前日IVを引き直す。
        # 片翼の行使価格しか無い足もあるので、0 を渡して取れる方だけ使う。
        if r.get("p2s") or r.get("c2s"):
            try:
                p2_prev, c2_prev, _ = self.option_engine.get_prev_day_option_iv(
                    f"nk-{month}", OptionPrevIvType.SAME_STRIKE,
                    r.get("p2s") or 0, r.get("c2s") or 0,
                    atm_strike, reference_dt,
                )
            except Exception:
                return
            if r.get("p2") and p2_prev:
                r["d_p2"] = r["p2"] - p2_prev * 100
            if r.get("c2") and c2_prev:
                r["d_c2"] = r["c2"] - c2_prev * 100

    # ------------------------------------------------------------ ピン留め
    # 系列 → (固定する行使価格を持つ行のキー, 使う銘柄の種別)。ATM は
    # 同じ行使価格の C と P の平均（前日側の ATM IV と同じ作り方）。
    PIN_SERIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("atm", "as", ("C", "P")),
        ("put", "ps", ("P",)),
        ("call", "cs", ("C",)),
        ("p2", "p2s", ("P",)),
        ("c2", "c2s", ("C",)),
    )

    def _pin_symbol(self, cp: str, strike: int) -> str:
        return f"nk-{self.month_combo.currentText()}-{cp}-{int(strike)}"

    def _pin_symbols(self) -> set[str]:
        return {
            self._pin_symbol(cp, self._pin_strikes[series])
            for series, _strike_key, cps in self.PIN_SERIES
            if self._pin_strikes.get(series)
            for cp in cps
        }

    def _anchor_pinned(self, rows: list[dict]) -> None:
        """行使価格を最新の足に固定する（IV時系列チャートのピン留めと同じ）。"""
        self._pin_strikes = {}
        if not rows:
            return
        last: dict = rows[-1]
        for series, strike_key, _cps in self.PIN_SERIES:
            strike = last.get(strike_key)
            if strike:
                self._pin_strikes[series] = int(strike)

    def _load_pinned_iv(self, rows: list[dict]) -> None:
        """固定した銘柄の15分足IVをDBから読む。

        記録側は15分足を毎分同じ時刻で上書きするので、同じ範囲なら前回の
        最終時刻から読み直すだけでよい（形成中の足もそこで新しい値になる）。
        読むのは全銘柄の15分足なので重い。ピン留めがONのときだけ呼ぶ。
        """
        symbols: set[str] = self._pin_symbols()
        if not rows or not symbols:
            self._pin_iv, self._pin_times = {}, {}
            return

        minutes: int = self._interval_minutes()
        lookback: timedelta = (
            timedelta(days=1) if minutes >= 1440 else timedelta(minutes=15)
        )
        window_start: datetime = rows[0]["dt"] - lookback
        end: datetime = self._end_datetime()
        key: tuple = (self.month_combo.currentText(), frozenset(symbols), window_start)

        if key != self._pin_key or self._pin_dt is None:
            self._pin_key = key
            self._pin_iv = {}
            self._pin_dt = None
            start: datetime = window_start
        else:
            start = self._pin_dt

        try:
            bars: list[BarData] = get_database().load_option_data(
                symbol="", exchange=Exchange.JPX,
                interval=Interval.MINUTE15, start=start, end=end,
            )
        except Exception:
            bars = []
        for bar in bars:
            if bar.symbol not in symbols or not bar.iv:
                continue
            self._pin_iv.setdefault(bar.symbol, {})[bar.datetime] = bar.iv * 100
            if self._pin_dt is None or bar.datetime > self._pin_dt:
                self._pin_dt = bar.datetime

        self._pin_times = {
            symbol: sorted(values) for symbol, values in self._pin_iv.items()
        }

    def _row_window(self, rows: list[dict], i: int) -> tuple[datetime, datetime]:
        """i 本目の足に入る15分足の範囲 [lo, end)。その中の最後の15分足を使う。"""
        r: dict = rows[i]
        minutes: int = self._interval_minutes()
        if minutes >= 1440:
            end: datetime = r["dt"].replace(
                hour=self.DAILY_END_HOUR, minute=self.DAILY_END_MINUTE
            )
            return end - timedelta(days=1), end
        end = r["dt"] + timedelta(minutes=minutes)
        if i + 1 < len(rows):
            end = min(end, rows[i + 1]["dt"])
        lo: datetime = r["dt"].replace(minute=r["dt"].minute - r["dt"].minute % 15)
        return lo, end

    def _pin_db_iv(self, symbol: str, lo: datetime, end: datetime) -> float | None:
        times: list[datetime] | None = self._pin_times.get(symbol)
        if not times:
            return None
        j: int = bisect.bisect_left(times, end) - 1
        if j < 0 or times[j] < lo:
            return None
        return self._pin_iv[symbol][times[j]]

    def _live_pin_ivs(self) -> dict[str, float]:
        """固定した銘柄のライブIV(%)。OptionMaster のチェーンから読む。"""
        chain = self._live_chain()
        symbols: set[str] = self._pin_symbols()
        if chain is None or not symbols:
            return {}
        live: dict[str, float] = {}
        for cp, options in (("C", chain.calls), ("P", chain.puts)):
            for option in options.values():
                strike = getattr(option, "strike_price", 0)
                iv = getattr(option, "mid_impv", 0)
                if not strike or not iv:
                    continue
                symbol: str = self._pin_symbol(cp, strike)
                if symbol in symbols:
                    live[symbol] = iv * 100
        return live

    def apply_pinned(
        self, r: dict, lo: datetime, end: datetime,
        live: dict[str, float] | None = None,
    ) -> None:
        """ピン留め線の IV（pin_*）と前日比（d_pin_*）をその足に付ける。

        前日比は apply_prev_day_diff と同じ: 同じ行使価格の前日の引けとの差
        （基準固定なら直近の引け）。live があれば DB の値より優先する。
        """
        for series, _strike_key, _cps in self.PIN_SERIES:
            r["pin_" + series] = None
            r["d_pin_" + series] = None
        month: str = self.month_combo.currentText()
        if not month or not self._pin_strikes:
            return

        def iv_of(cp: str, strike: int) -> float | None:
            symbol: str = self._pin_symbol(cp, strike)
            if live and symbol in live:
                return live[symbol]
            return self._pin_db_iv(symbol, lo, end)

        for series, _strike_key, cps in self.PIN_SERIES:
            strike = self._pin_strikes.get(series)
            if not strike:
                continue
            values = [v for v in (iv_of(cp, strike) for cp in cps) if v]
            if values:
                r["pin_" + series] = sum(values) / len(values)

        reference_dt: datetime = (
            datetime.now(DB_TZ) if self.fixed_ref_check.isChecked() else r["dt"]
        )
        pins: dict[str, int] = self._pin_strikes
        try:
            p_prev, c_prev, a_prev = self.option_engine.get_prev_day_option_iv(
                f"nk-{month}", OptionPrevIvType.SAME_STRIKE,
                pins.get("put", 0), pins.get("call", 0), pins.get("atm", 0),
                reference_dt,
            )
            p2_prev, c2_prev, _ = self.option_engine.get_prev_day_option_iv(
                f"nk-{month}", OptionPrevIvType.SAME_STRIKE,
                pins.get("p2", 0), pins.get("c2", 0), pins.get("atm", 0),
                reference_dt,
            )
        except Exception:
            return
        for series, prev in (
            ("atm", a_prev), ("put", p_prev), ("call", c_prev),
            ("p2", p2_prev), ("c2", c2_prev),
        ):
            value = r.get("pin_" + series)
            if value and prev:
                r["d_pin_" + series] = value - prev * 100

    def _apply_pinned_all(self, rows: list[dict]) -> None:
        for i, r in enumerate(rows):
            lo, end = self._row_window(rows, i)
            self.apply_pinned(r, lo, end)

    def _prepare_pinned(self, rows: list[dict], reanchor: bool = True) -> None:
        """行使価格を固定し直し、15分足を読んで全部の足に付ける。"""
        if reanchor or not self._pin_strikes:
            self._anchor_pinned(rows)
        self._load_pinned_iv(rows)
        self._apply_pinned_all(rows)
        # 形成中の足（最後の点）はライブ値で上書きする。休場中・週末は
        # 形成中の足が無いので、DBの値のまま（株価チャットの iv_item と同じ）。
        if self._is_live_row(rows):
            live: dict[str, float] = self._live_pin_ivs()
            if live:
                lo, end = self._row_window(rows, len(rows) - 1)
                self.apply_pinned(rows[-1], lo, end, live)

    def _is_live_row(self, rows: list[dict]) -> bool:
        """最後の足が形成中か（終了＝現在、立会中、足の終わりがまだ来ていない）。

        株価チャットの iv_item._is_live_bar と同じ判定。休場中（06:00〜08:45、
        15:45〜17:00、週末、祝日の休場モード）は形成中の足が無いので、
        チェーンのライブ値で最後の点を描き直さない。
        """
        if not rows or not self.now_end_check.isChecked():
            return False
        if not self._market_open():
            return False
        _lo, end = self._row_window(rows, len(rows) - 1)
        return end > datetime.now(DB_TZ)

    def _on_pinned_toggled(self, checked: bool) -> None:
        if checked and self._all_rows:
            self._prepare_pinned(self._all_rows)
        self._redraw_only()

    # -------------------------------------------------------------- cursor
    def _on_draw(self, event) -> None:
        """Cache the freshly drawn canvas (cursor artists are excluded)."""
        try:
            self._background = self.canvas.copy_from_bbox(self.fig.bbox)
        except Exception:
            self._background = None

    def _blit_cursor(self) -> None:
        """Repaint just the cursor over the cached canvas.

        A full redraw of this grid costs 0.2-1.5s depending on the bar count,
        which would make the cursor unusable; blitting keeps it instant."""
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for line in self._cursor_lines:
            if line.axes is not None:
                line.axes.draw_artist(line)
        for (ax, hline, _kind), tag in zip(self._cursor_hlines, self._cursor_tags):
            if hline.get_visible():
                ax.draw_artist(hline)
            if tag.get_visible():
                ax.draw_artist(tag)
        if self._cursor_box is not None and self._cursor_box.get_visible():
            self._cursor_box.axes.draw_artist(self._cursor_box)
        self.canvas.blit(self.fig.bbox)

    def _on_mouse_move(self, event) -> None:
        """Show the values of the bar under the mouse."""
        rows: list[dict] = getattr(self, "_rows", [])
        if not self.cursor_check.isChecked():
            return
        if not rows or event.inaxes is None or event.xdata is None:
            return

        ix: int = int(round(event.xdata))
        ix = max(0, min(len(rows) - 1, ix))
        # 再描画後に同じ場所へ戻せるよう、位置を覚えておく
        if event.inaxes in self._panels:
            self._cursor_state = (
                ix,
                float(event.ydata) if event.ydata is not None else 0.0,
                self._panels.index(event.inaxes),
            )
        # Repaint when the bar changes or the pointer moves a pixel vertically
        # (the horizontal hair has to follow it), but not on identical events.
        key: tuple = (ix, int(event.y or 0), id(event.inaxes))
        if key == self._cursor_key:
            return
        self._cursor_key = key
        same_bar: bool = ix == self._cursor_ix
        self._cursor_ix = ix
        r: dict = rows[ix]

        # --- horizontal hair + value tag, only in the hovered panel
        n_bars: int = len(rows)
        box_on_right: bool = ix <= n_bars - 1 - (n_bars - 1) * 0.2
        for (ax, hline, kind), tag in zip(self._cursor_hlines, self._cursor_tags):
            if ax is event.inaxes and event.ydata is not None:
                y: float = float(event.ydata)
                hline.set_ydata([y, y])
                hline.set_visible(True)
                # The tag sits on the LEFT of the hair by default: that keeps
                # it inside the axes at the right edge (where it used to be
                # clipped by the window) and clear of the info box, which
                # extends to the right. Only at the very left does it flip.
                x0, x1 = ax.get_xlim()
                near_left: bool = event.xdata < x0 + (x1 - x0) * 0.10
                tag.set_ha("left" if near_left else "right")
                tag.set_position((event.xdata + (0.8 if near_left else -0.8), y))
                tag.set_text(
                    f"{y:,.0f}" if kind in ("price", "vol") else f"{y:+.2f}"
                )
                tag.set_visible(True)
            else:
                hline.set_visible(False)
                tag.set_visible(False)

        if same_bar:
            # nothing else changed — just move the hair
            for line in self._cursor_lines:
                line.set_visible(True)
            self._blit_cursor()
            return

        def d(key: str) -> str:
            v = r.get(key)
            return "  ---" if v is None else f"{v:+5.2f}"

        # 時刻は足の「始まり–終わり」（IV推移のカーソルと同じ）
        time_text: str = bar_time_text(r["dt"], self._interval_minutes())
        parts: list[str] = [
            time_text,
            f"先物 {r['close']:,.0f} (O {r['open']:,.0f} H {r['high']:,.0f} L {r['low']:,.0f})",
        ]
        diff_label: str = (
            "基準日比" if self.fixed_ref_check.isChecked() else "前日比"
        )
        # 行使価格も出す: Δ0.1 の銘柄は日をまたぐと入れ替わるので、どの
        # 行使価格の数字を見ているのかが分からないと読み違える。
        def k(key: str) -> str:
            strike = r.get(key)
            return f"({int(strike)})" if strike else "(--------)"

        def qty(buy_key: str, sell_key: str) -> str:
            """「買手が攻めた枚数 / 売手が攻めた枚数」。

            0 枚は 0 と書くより - の方が、数字の並びの中で「約定が
            無い」と即座に分かる。
            """
            bought, sold = r.get(buy_key), r.get(sell_key)
            if bought is None and sold is None:
                return "---"

            def one(value) -> str:
                return f"{value:.0f}" if value else "-"

            return f"{one(bought)}/{one(sold)}"

        def volume_suffix(buy_key: str, sell_key: str) -> str:
            """枚数を出しているときだけ、系列行の末尾に付ける。"""
            if not self.volume_check.isChecked():
                return ""
            return "  " + qty(buy_key, sell_key)

        if self.atm_check.isChecked():
            parts.append(f"ATM{k('as')} {r['atm']:5.2f} ({diff_label} {d('d_atm')})")
        if self.put_check.isChecked():
            parts.append(f"PUT{k('ps')} {r['put']:5.2f} ({diff_label} {d('d_put')})")
        if self.call_check.isChecked():
            parts.append(f"CALL{k('cs')} {r['call']:5.2f} ({diff_label} {d('d_call')})")
        # ピン留め線（固定行使価格）: 出している系列だけ
        pin_lines: list[tuple[str, int, float | None, str]] = []
        if self.pinned_check.isChecked():
            for series, name, shown in (
                ("atm", "ATM", self.atm_check.isChecked()),
                ("put", "PUT", self.put_check.isChecked()),
                ("call", "CALL", self.call_check.isChecked()),
                ("p2", "PUT15", self.d002_put_check.isChecked()),
                ("c2", "CALL08", self.d002_call_check.isChecked()),
            ):
                strike = self._pin_strikes.get(series)
                if shown and strike:
                    pin_lines.append(
                        (name, strike, r.get("pin_" + series), d("d_pin_" + series))
                    )
        for name, strike, iv, diff in pin_lines:
            iv_text: str = "  ---" if iv is None else f"{iv:5.2f}"
            parts.append(f"{name}固({strike}) {iv_text} ({diff_label} {diff})")
        if self.sigma_check.isChecked() and r.get("d_sigma") is not None:
            parts.append(f"先物σ {r['d_sigma']:+.2f}")
        if self.volume_check.isChecked():
            volume_parts: list[str] = []
            if self.atm_check.isChecked():
                volume_parts.append(f"ATM {qty('v_abv', 'v_asv')}")
            if self.put_check.isChecked():
                volume_parts.append(f"PUT {qty('v_pbv', 'v_psv')}")
            if self.call_check.isChecked():
                volume_parts.append(f"CALL {qty('v_cbv', 'v_csv')}")
            if volume_parts:
                parts.append("枚数(買/売) " + " ".join(volume_parts))
        if r.get("roll"):
            parts.append(f"行使価格変更 P{r['ps']}/C{r['cs']}")
        self.cursor_label.setText("　|　".join(parts))

        for line in getattr(self, "_cursor_lines", []):
            line.set_xdata([ix, ix])
            line.set_visible(True)

        if self._cursor_box is not None:
            lines: list[str] = [
                time_text,
                f"先物 {r['close']:,.0f}",
                f"  H {r['high']:,.0f}  L {r['low']:,.0f}",
            ]
            if self.atm_check.isChecked():
                lines.append(f"ATM  {k('as')} {r['atm']:6.2f} ({d('d_atm')})"
                             + volume_suffix('v_abv', 'v_asv'))
            if self.put_check.isChecked():
                lines.append(f"PUT  {k('ps')} {r['put']:6.2f} ({d('d_put')})"
                             + volume_suffix('v_pbv', 'v_psv'))
            if self.call_check.isChecked():
                lines.append(f"CALL {k('cs')} {r['call']:6.2f} ({d('d_call')})"
                             + volume_suffix('v_cbv', 'v_csv'))
            for name, strike, iv, diff in pin_lines:
                iv_text = "   ---" if iv is None else f"{iv:6.2f}"
                lines.append(f"{name}固 ({strike}) {iv_text} ({diff})")
            if self.sigma_check.isChecked() and r.get("d_sigma") is not None:
                lines.append(f"先物σ      {r['d_sigma']:+6.2f}")
            lines.append(f"   {diff_label}"
                         + ("　枚数 買/売" if self.volume_check.isChecked() else ""))
            if r.get("roll"):
                lines.append("行使価格変更")
            self._cursor_box.set_ha("left" if box_on_right else "right")
            self._cursor_box.set_position((ix + (0.5 if box_on_right else -0.5), 0.985))
            self._cursor_box.set_text("\n".join(lines))
            self._cursor_box.set_visible(True)

        self._blit_cursor()

    def _hide_cursor(self) -> None:
        """カーソルの線・ラベル・情報ボックスをすべて隠す。"""
        self._cursor_ix = -1
        self._cursor_key = ()
        for line in getattr(self, "_cursor_lines", []):
            line.set_visible(False)
        for _ax, hline, _kind in getattr(self, "_cursor_hlines", []):
            hline.set_visible(False)
        for tag in getattr(self, "_cursor_tags", []):
            tag.set_visible(False)
        if self._cursor_box is not None:
            self._cursor_box.set_visible(False)

    def _on_cursor_toggled(self, checked: bool) -> None:
        """カーソルを出す/出さない。"""
        if checked:
            self._restore_cursor()
            return
        self._hide_cursor()
        self.cursor_label.setText("")
        self._blit_cursor()

    def _restore_cursor(self) -> None:
        """描き直したあと、カーソルを最後の位置へ戻す。

        図を作り直すとカーソルの部品は全部新品（非表示）になるので、
        覚えておいた位置でマウス移動と同じ処理を一度流す。
        """
        if not self.cursor_check.isChecked() or self._cursor_state is None:
            return
        if not self._rows or not self._panels:
            return

        ix, y, panel = self._cursor_state
        if panel < 0 or panel >= len(self._panels):
            return
        ix = max(0, min(len(self._rows) - 1, ix))

        # マウス移動と同じ経路を通すための、最小限のイベント。
        event = SimpleNamespace(
            inaxes=self._panels[panel], xdata=float(ix), ydata=y, x=0.0, y=0.0
        )
        self._cursor_key = ()
        self._cursor_ix = -1
        self._on_mouse_move(event)

    def _on_range_trend_toggled(self, checked: bool) -> None:
        """ツールを切ると、引きかけの範囲は捨てる。"""
        if not checked:
            self._range_pending = None

    def _on_canvas_click(self, event) -> None:
        """先物チャートのクリック: 左で範囲を作り、右で消す。"""
        rows: list[dict] = getattr(self, "_rows", [])
        if not rows or not self._panels or event.inaxes is not self._panels[0]:
            return
        if event.xdata is None:
            return

        ix: int = max(0, min(len(rows) - 1, int(round(event.xdata))))

        if event.button == 3:               # 右クリック = 一番近い線を消す
            if self._remove_range_at(event):
                self._save_settings()
                self._show(self._all_rows or rows)
            return

        if event.button != 1 or not self.range_trend_check.isChecked():
            return

        if self._range_pending is None:
            self._range_pending = rows[ix]["dt"]
            return

        start, end = self._range_pending, rows[ix]["dt"]
        self._range_pending = None
        if start == end:
            return
        self._range_trends.append((min(start, end), max(start, end)))
        self._save_settings()
        self._show(self._all_rows or rows)

    def _remove_range_at(self, event) -> bool:
        """クリック位置に一番近い範囲トレンド線を消す。"""
        if not self._range_geoms or event.x is None:
            return False

        axes = self._panels[0]
        nearest: int | None = None
        best: float = 12.0                  # これより遠ければ消さない（ピクセル）
        for which, segments in self._range_geoms:
            for x0, y0, x1, y1 in segments:
                px0, py0 = axes.transData.transform((x0, y0))
                px1, py1 = axes.transData.transform((x1, y1))
                distance: float = _point_segment_distance(
                    event.x, event.y, px0, py0, px1, py1
                )
                if distance < best:
                    best = distance
                    nearest = which
        if nearest is None:
            return False
        del self._range_trends[nearest]
        return True

    def _on_mouse_leave(self, event) -> None:
        self._cursor_ix = -1
        self._cursor_key = ()
        for line in getattr(self, "_cursor_lines", []):
            line.set_visible(False)
        for _ax, hline, _kind in getattr(self, "_cursor_hlines", []):
            hline.set_visible(False)
        for tag in getattr(self, "_cursor_tags", []):
            tag.set_visible(False)
        if self._cursor_box is not None:
            self._cursor_box.set_visible(False)
        self._blit_cursor()

    # ---------------------------------------------------------------- live
    def _live_chain(self):
        """The ChainData for the selected 限月, or None."""
        month: str = self.month_combo.currentText()
        if not month:
            return None
        try:
            portfolio = self.option_engine.get_portfolio(self.portfolio_name)
        except Exception:
            return None
        for chain_symbol, chain in portfolio.chains.items():
            if chain_symbol.split(".")[0].endswith(month):
                return chain
        return None

    def _live_refresh(self) -> None:
        """Fold the newest tick into the forming bar and repaint.

        No database access at all: the futures price comes from the tick and
        ATM / Δ0.1 Put / Δ0.1 Call IV straight from OptionMaster's live chain —
        the very same values the recorder writes onto the minute bars. Only the
        last bucket is touched; the history stays as the last DB load left it.
        """
        if not self._tick_dirty or not self.isVisible():
            return
        self._tick_dirty = False
        # 引け直前のティックが、引け後の描き直しで最後の点を作らないように
        if not self._market_open():
            return

        rows: list[dict] = self._all_rows
        if not rows or not self._tick_price:
            return

        # Follow the running session. A rollover (day → night) moves 開始, and
        # that is the one case the tick path cannot patch up — reload instead.
        if self.auto_start_check.isChecked():
            before: datetime = self._start_datetime()
            self._sync_start_edit()
            if self._start_datetime() != before:
                self.run_analysis()
                return
        self._sync_end_edit()

        minutes: int = self._interval_minutes()
        now: datetime = datetime.now(DB_TZ)
        floor: datetime = self.bucket_floor(now, minutes)
        last: dict = rows[-1]
        price: float = self._tick_price

        if floor == last["dt"]:
            last["high"] = max(last["high"], price)
            last["low"] = min(last["low"], price)
            last["close"] = price
        elif floor > last["dt"]:
            last = dict(
                dt=floor, open=price, high=price, low=price, close=price,
                atm=last["atm"], put=last["put"], call=last["call"],
                lvl=last.get("lvl", 0.0), pc=last.get("pc", 0.0),
                vi=last.get("vi", 0.0), vi_m1=last.get("vi_m1", 0.0),
                ps=last["ps"], cs=last["cs"],
                p2=last.get("p2", 0.0), c2=last.get("c2", 0.0),
                p2s=last.get("p2s", 0), c2s=last.get("c2s", 0),
                **{key: last.get(key) for key, _field in _VOLUME_FIELDS},
            )
            rows.append(last)
        else:
            return                      # tick belongs to a closed bucket

        # live IVs from the chain (same fields the recorder stores on the bar)
        chain = self._live_chain()
        if chain is not None:
            if chain.atm_impv:
                last["atm"] = chain.atm_impv * 100
            if chain.atm_level_iv:
                last["lvl"] = chain.atm_level_iv * 100
            # 前日終値はティックが持っている（夜間に入れば翌日の値に切り替わる）
            underlying = getattr(chain, "underlying", None)
            if underlying is not None and underlying.tick and underlying.tick.pre_close:
                last["pc"] = underlying.tick.pre_close
            if underlying is not None and underlying.tick and getattr(
                underlying.tick, "n225_vi", 0
            ):
                last["vi"] = underlying.tick.n225_vi
            if underlying is not None and underlying.tick and getattr(
                underlying.tick, "n225_vi_m1", 0
            ):
                last["vi_m1"] = underlying.tick.n225_vi_m1
            # 約定枚数はチェーン側が系列ごとに積んでいる累計値
            for key, field in _VOLUME_FIELDS:
                value = getattr(chain, field, None)
                if value is not None:
                    last[key] = value
            if chain.eris_p_iv:
                last["put"] = chain.eris_p_iv * 100
            if chain.eris_c_iv:
                last["call"] = chain.eris_c_iv * 100
            if chain.eris_p_strike:
                last["ps"] = int(chain.eris_p_strike)
            if chain.eris_c_strike:
                last["cs"] = int(chain.eris_c_strike)
            if chain.delta002_p_iv:
                last["p2"] = chain.delta002_p_iv * 100
            if chain.delta002_c_iv:
                last["c2"] = chain.delta002_c_iv * 100
            if chain.delta002_p_strike:
                last["p2s"] = int(chain.delta002_p_strike)
            if chain.delta002_c_strike:
                last["c2s"] = int(chain.delta002_c_strike)

        prev = rows[-2] if len(rows) > 1 else None
        last["roll"] = bool(
            prev and (
                (last["ps"] and prev["ps"] and last["ps"] != prev["ps"])
                or (last["cs"] and prev["cs"] and last["cs"] != prev["cs"])
            )
        )
        self.apply_prev_day_diff(last)
        self.apply_volume_delta(last, rows[-2] if len(rows) > 1 else None)
        # ピン留め線の最後の点: 固定した行使価格のIVをチェーンから直接読む
        # （行使価格は付け直さない。付け直しは「更新」で）。
        if self.pinned_check.isChecked() and self._pin_strikes:
            lo, end = self._row_window(rows, len(rows) - 1)
            self.apply_pinned(last, lo, end, self._live_pin_ivs())
        self._show(rows)

    # -------------------------------------------------------------- render
    def _show(self, rows: list[dict]) -> None:
        """Slice the evaluated history to 開始 + 最大本数 and draw it."""
        start: datetime = self._start_datetime()
        shown: list[dict] = [r for r in rows if r["dt"] >= start]
        max_bars: int = self.max_bars_spin.value()
        self._truncated = len(shown) > max_bars
        if self._truncated:
            shown = shown[-max_bars:]
        self.update_chart(shown)

    def _on_fixed_ref_toggled(self, _checked: bool) -> None:
        """基準日の取り方を変える。DBは読み直さず前日比だけ計算し直す。"""
        if not self._all_rows:
            self.run_analysis()
            return
        for r in self._all_rows:
            self.apply_prev_day_diff(r)
        if self.pinned_check.isChecked():
            self._prepare_pinned(self._all_rows, reanchor=False)
        self._show(self._all_rows)

    def _redraw_only(self, *_args) -> None:
        """Re-draw from the rows already loaded.

        Colours, transparency, visibility and 最大本数 only change how the data
        is shown, so there is no reason to go back to the database for them.
        """
        if self._all_rows:
            self._show(self._all_rows)
        else:
            self.run_analysis()

    def run_analysis(self, *_args) -> None:
        self.status_label.setText(
            "最終更新: " + datetime.now().strftime("%H:%M:%S")
        )
        rows: list[dict] = self.build_buckets()
        self._all_rows = rows
        self._tick_dirty = False
        if self.pinned_check.isChecked():
            self._prepare_pinned(rows)
        # A pinned start plus a fine 時間足 can run to hundreds of columns;
        # _show keeps the newest 最大本数 so the grid stays readable.
        self._show(rows)

    def update_chart(self, rows: list[dict]) -> None:
        self.fig.clear()
        self._rows = rows
        self._cursor_lines = []
        self._cursor_hlines = []
        self._cursor_tags = []
        self._cursor_ix = -1
        self._cursor_key = ()
        self._cursor_box = None
        self._background = None

        if not rows:
            ax = self.fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.5, "データなし（限月・開始/終了時刻を確認してください）",
                    ha="center", va="center", color="#888888", fontsize=13)
            self.canvas.draw()
            self.cursor_label.setText("データなし")
            return

        n: int = len(rows)
        x = np.arange(n)
        # 何を0にしているかで呼び名が変わる
        diff_label: str = (
            "基準日比" if self.fixed_ref_check.isChecked() else "前日比"
        )

        # Margins in pixels rather than fractions: on a tall window a 6% top
        # margin turns into a wide empty band above the 先物 panel, and a 5.5%
        # left margin wastes an inch on a wide one.
        w_px: float = max(1.0, self.fig.get_size_inches()[0] * self.fig.dpi)
        h_px: float = max(1.0, self.fig.get_size_inches()[1] * self.fig.dpi)
        show_volume: bool = self.volume_check.isChecked()
        # 先物 : 前日比IV の高さの比（「高さ」で選んだもの）
        futures_share: float = (
            self.panel_ratio_combo.currentData() or self.FUTURES_PANEL_SHARE
        )
        top_margin: float = min(0.12, 26.0 / h_px)
        bottom_margin: float = min(0.12, 28.0 / h_px)
        # 株価チャートはパネルどうしを隙間なく積む（GraphicsLayout の
        # setSpacing(0)）。見比べられるよう、ここも間を空けない。
        hspace: float = 0.0
        # 高さの配り方も株価チャートに合わせる。動いている株価チャートを
        # 実測すると 先物586px / IV417px / 出来高52px だったので、その比で
        # 分ける。枚数は窓を広げても太らないよう、ピクセルで止める。
        panel_px: float = h_px * (1.0 - top_margin - bottom_margin)
        if show_volume:
            volume_px: float = min(self.VOLUME_PANEL_PX, panel_px * 0.2)
            rest_px: float = max(2.0, panel_px - volume_px)
            futures_px: float = rest_px * futures_share
            height_ratios: list[float] = [
                futures_px, rest_px - futures_px, volume_px,
            ]
        else:
            height_ratios = [
                futures_share, 1.0 - futures_share,
            ]
        gs = self.fig.add_gridspec(
            len(height_ratios), 1, height_ratios=height_ratios, hspace=hspace,
            # 目盛りと軸ラベルを右に出すので、左は最小限・右に場所を取る
            left=min(0.04, 12.0 / w_px),
            right=1.0 - min(0.13, 76.0 / w_px),
            top=1.0 - top_margin,
            bottom=bottom_margin,
        )
        ax_fut = self.fig.add_subplot(gs[0, 0])
        ax_iv = self.fig.add_subplot(gs[1, 0], sharex=ax_fut)
        ax_vol = self.fig.add_subplot(gs[2, 0], sharex=ax_fut) if show_volume else None
        panels: list = [ax_fut, ax_iv] + ([ax_vol] if ax_vol is not None else [])
        # 目盛りの数値も軸ラベルも右側へ（株価チャートと同じ並び）
        for panel in panels:
            panel.yaxis.tick_right()
            panel.yaxis.set_label_position("right")
        self._panels = panels
        ax_bottom = panels[-1]

        # ---- futures OHLC bars
        # Batched into three collections instead of ~3 artists per bar: at 600
        # bars that is the difference between ~1.5s and ~0.2s per redraw.
        body_w: float = 0.62
        up_color: str = "#ff4b4b"
        down_color: str = "#4bffff"
        wick_segs: list = []
        wick_colors: list[str] = []
        filled_bodies: list = []        # 陽線
        hollow_bodies: list = []        # 陰線
        for i, r in enumerate(rows):
            up: bool = r["close"] >= r["open"]
            color: str = up_color if up else down_color
            body_top: float = max(r["open"], r["close"])
            body_bottom: float = min(r["open"], r["close"])
            # ヒゲ: only the shadows outside the body, so nothing runs through
            # a hollow 陰線 — CandleItem's black-filled body hides it the same
            # way, and here the black ground does it.
            if r["high"] > body_top:
                wick_segs.append([(i, body_top), (i, r["high"])])
                wick_colors.append(color)
            if body_bottom > r["low"]:
                wick_segs.append([(i, r["low"]), (i, body_bottom)])
                wick_colors.append(color)
            top: float = body_bottom + max(body_top - body_bottom, 0.01)
            verts = [
                (i - body_w / 2, body_bottom), (i + body_w / 2, body_bottom),
                (i + body_w / 2, top), (i - body_w / 2, top),
            ]
            (filled_bodies if up else hollow_bodies).append(verts)

        # zorder は週線やσ線より前。陰線の中身は「透明」ではなく地色の黒で
        # 塗る（株価チャートの CandleItem と同じ）。none のままだと、裏を
        # 通っている週線やσの線が胴の中に透けて、足が読みにくくなる。
        if wick_segs:
            ax_fut.add_collection(LineCollection(
                wick_segs, colors=wick_colors, linewidths=1.0, zorder=2.2
            ))
        if filled_bodies:
            ax_fut.add_collection(PolyCollection(
                filled_bodies, facecolors=up_color, edgecolors=up_color,
                linewidths=1.0, zorder=2.2
            ))
        if hollow_bodies:
            ax_fut.add_collection(PolyCollection(
                hollow_bodies, facecolors="#000000", edgecolors=down_color,
                linewidths=1.0, zorder=2.2
            ))

        # ---- 前日先物（0σ）と ±0.5σ
        # 株価チャートの基準線と同じで、0σ＝前日終値、±0.5σ＝前日終値 ×
        # (1 ± ATM日率IV × 0.5)。ATM日率IV = ATM IV(年率) / √252。
        # セッションをまたぐと前日終値が変わるので、バーごとの階段線で引く。
        base_x: list[float] = []
        base_y: list[float] = []
        base_daily: list[float] = []        # その足のATM日率IV
        for i, r in enumerate(rows):
            prev_close: float = r.get("pc") or 0.0
            if not prev_close:
                continue
            base_x.append(i)
            base_y.append(prev_close)
            base_daily.append((r.get("atm") or 0.0) / 100.0 / (252 ** 0.5))

        # Collections do not autoscale the view, so set the price range here.
        # 0σ は基準線なので範囲に含める。±0.5σ は「入れば描く」だけで、
        # そのために軸を広げることはしない（ローソクが潰れてしまうため）。
        lo_px: float = min(r["low"] for r in rows)
        hi_px: float = max(r["high"] for r in rows)
        if base_y:
            lo_px = min(lo_px, min(base_y))
            hi_px = max(hi_px, max(base_y))
        pad_px: float = (hi_px - lo_px) * 0.06 or 1.0
        ax_fut.set_ylim(lo_px - pad_px, hi_px + pad_px)

        if base_x:
            # 前日終値が切り替わる足（セッションの切れ目）で線を切る。
            # つなぐと段差が縦棒になって、価格帯を横切る線に見えてしまう。
            breaks: set = {
                k for k in range(1, len(base_y)) if base_y[k] != base_y[k - 1]
            }

            def split_at_sessions(values: list) -> tuple[list, list]:
                """切れ目に欠測を挟んで、線をつながらなくする。"""
                xs: list = []
                ys: list = []
                for k, (x, value) in enumerate(zip(base_x, values)):
                    if k in breaks:
                        xs.append(x)
                        ys.append(float("nan"))
                    xs.append(x)
                    ys.append(value)
                return xs, ys

            ax_fut.plot(
                *split_at_sessions(base_y),
                color="#ffff00", linewidth=0.9, linestyle=":",
                alpha=0.9, zorder=0.8, drawstyle="steps-mid",
            )
            ax_fut.annotate(
                f"0σ {base_y[0]:.0f}", xy=(base_x[0], base_y[0]), xytext=(6, 0),
                textcoords="offset points", color="#ffff00", fontsize=8,
                va="center", ha="left", zorder=4,
            )
            y_lo, y_hi = ax_fut.get_ylim()

            def sigma_axis_tag(price: float, tag_color: str) -> None:
                """σの段の値段を右の目盛り列に出す（点数図と同じ札）。
                裏の目盛りの数字と重なるので地色を敷いて隠す。現在値の
                タグ（zorder 6）より奥に置く。"""
                if not (y_lo <= price <= y_hi):
                    return
                ax_fut.annotate(
                    f"{price:,.0f}",
                    xy=(1.0, price), xycoords=ax_fut.get_yaxis_transform(),
                    xytext=(3, 0), textcoords="offset points",
                    color=tag_color, fontsize=8, va="center", ha="left",
                    bbox=dict(boxstyle="square,pad=0.2", fc="#101418",
                              ec="none"),
                    annotation_clip=False, zorder=5,
                )

            # 値段は最新の足の段（右端で線が終わる高さ）
            sigma_axis_tag(base_y[-1], "#ffff00")
            for mult in SIGMA_STEPS:
                for sign, color in ((1.0, "#ff4b4b"), (-1.0, "#4bffff")):
                    ys: list[float] = [
                        pc * (1 + sign * daily * mult)
                        for pc, daily in zip(base_y, base_daily)
                    ]
                    # セッションごとに前日終値が変わるので、同じσでも入る区間と
                    # 入らない区間がある。全部が収まるときだけ描くと 1本も出ないので、
                    # どこかが見えるなら描く（Y軸は固定なので、はみ出した分は切られる）。
                    inside: list[int] = [
                        k for k, value in enumerate(ys) if y_lo <= value <= y_hi
                    ]
                    if not inside:
                        continue    # 全区間が軸の外 → 描かない
                    ax_fut.plot(
                        *split_at_sessions(ys),
                        color=color, linewidth=0.9, linestyle="--",
                        alpha=0.8, zorder=0.8, drawstyle="steps-mid",
                    )
                    anchor: int = inside[0]     # ラベルは見えている最初の位置へ
                    ax_fut.annotate(
                        f"{sign * mult:+.1f}σ {ys[anchor]:.0f}",
                        xy=(base_x[anchor], ys[anchor]), xytext=(6, 0),
                        textcoords="offset points", color=color, fontsize=8,
                        va="center", ha="left", zorder=4,
                    )
                    sigma_axis_tag(ys[-1], color)
        # ---- 範囲トレンド（手動）
        # 選んだ範囲の高値どうし・安値どうしを結んで延ばす。線は破線にして、
        # σや現在値の線と区別する。範囲は時刻で持っているので、足が流れても
        # 同じ場所に残る（表示外の範囲は描かない）。
        self._range_geoms = []
        if self._range_trends:
            times: list = [r["dt"] for r in rows]
            for which, (start_dt, end_dt) in enumerate(self._range_trends):
                if end_dt < times[0] or start_dt > times[-1]:
                    continue
                start_ix: int = min(
                    range(n), key=lambda i: abs(times[i] - start_dt)
                )
                end_ix: int = min(range(n), key=lambda i: abs(times[i] - end_dt))
                if start_ix > end_ix:
                    start_ix, end_ix = end_ix, start_ix
                lines = self._range_trend_lines(rows, start_ix, end_ix)
                if lines is None:
                    continue
                drawn: list[tuple[float, float, float, float]] = []
                for segment, line_color in zip(lines, ("#ffa500", "#00ff80")):
                    if segment is None:
                        continue
                    x0, y0, x1, y1 = segment
                    ax_fut.plot(
                        [x0, x1], [y0, y1], color=line_color, linewidth=1.4,
                        linestyle="--", alpha=0.9, zorder=3.5,
                    )
                    drawn.append(segment)
                if drawn:
                    self._range_geoms.append((which, drawn))

        # ---- 現在値（株価チャートの現在値線と同じ）
        # 最新の足の終値に横線を引き、右端に価格を出す。色は陽線/陰線に合わせる。
        last_row = rows[-1]
        last_price: float = last_row["close"]
        last_color: str = (
            up_color if last_row["close"] >= last_row["open"] else down_color
        )
        ax_fut.axhline(
            last_price, color=last_color, linewidth=0.9, alpha=0.9, zorder=3,
        )
        # 価格は右の目盛りの位置にタグとして出す（株価チャートの現在値と同じ）。
        # 軸の外なので、一番新しいローソクにかぶらない。
        ax_fut.annotate(
            f"{last_price:,.0f}",
            xy=(1.0, last_price), xycoords=ax_fut.get_yaxis_transform(),
            xytext=(3, 0), textcoords="offset points",
            ha="left", va="center", color="#101418", fontsize=9,
            bbox=dict(boxstyle="square,pad=0.25", fc=last_color, ec="none"),
            annotation_clip=False, zorder=6,
        )
        # 現在値が 0σ（前日終値）から何σ離れているかを、現在値タグのすぐ上に
        # 出す（株価チャートの先物パネルと同じ）。色は＋なら赤、−なら水色。
        now_sigma: float | None = self.futures_sigma(last_row)
        if now_sigma is not None:
            ax_fut.annotate(
                f"{now_sigma:+.2f}",
                xy=(1.0, last_price), xycoords=ax_fut.get_yaxis_transform(),
                xytext=(3, 8), textcoords="offset points",
                ha="left", va="bottom",
                color=up_color if now_sigma >= 0 else down_color, fontsize=8,
                bbox=dict(boxstyle="square,pad=0.2", fc="#101418", ec="none"),
                annotation_clip=False, zorder=6.5,
            )

        ax_fut.set_ylabel("先物", color="#cccccc", fontsize=10)
        ax_fut.tick_params(labelbottom=False, labelsize=9)
        ax_fut.grid(True, axis="y", alpha=0.15)
        last = rows[-1]
        ax_fut.set_title(
            f"nk-{self.month_combo.currentText()}   "
            f"{rows[0]['dt'].strftime('%m/%d %H:%M')} – {last['dt'].strftime('%H:%M')}   "
            f"{self.interval_combo.currentText()}足 {n}本   "
            f"{diff_label}IV（同一行使価格）"
            + ("　（最大{}本のため古い側を省略）".format(self.max_bars_spin.value())
               if self._truncated else ""),
            color="#dddddd", fontsize=11, loc="left", pad=4
        )

        # ---- ATM / PUT / CALL overlaid in one row
        # All three are 前日比 in IV points, so they share one scale honestly.
        #
        # Colours are the ones 株価チャート's iv_item uses for the same three
        # series, so a glance between the two windows needs no translation:
        # ATM = WHITE_COLOR, Δ0.1 Put = DOWN_COLOR (cyan), Δ0.1 Call =
        # RED_COLOR. Overlaps are handled by drawing the shortest bar in front
        # and every outline above every fill, not by hue.
        show_delta: bool = self.delta_lines_check.isChecked()
        specs = [
            (key, color, label)
            for key, color, label, shown in (
                ("d_atm", "#ffffff", "ATM", self.atm_check.isChecked() and show_delta),
                ("d_put", "#4bffff", "PUT Δ0.1", self.put_check.isChecked() and show_delta),
                ("d_call", "#ff0000", "CALL Δ0.1", self.call_check.isChecked() and show_delta),
                ("d_level", "#00ff80", "ATM 面の上下", self.level_check.isChecked()),
                ("d_p2", "#9b7bff", "PUT Δ0.15",
                 self.d002_put_check.isChecked() and show_delta),
                ("d_c2", "#ffa500", "CALL Δ0.08",
                 self.d002_call_check.isChecked() and show_delta),
                # 高さは d_sigma_y（IVのσ帯の物差し）、数字は d_sigma（σ）
                ("d_sigma_y", "#ffff00", "先物σ", self.sigma_check.isChecked()),
                ("d_vi", "#ff40ff", "日経VI", self.vi_check.isChecked()),
                ("d_vi_m1", IVTimeSeriesChart.VI_M1_COLOR, "VI 1限月",
                 self.vi_m1_check.isChecked()),
            )
            if shown
        ]
        # ピン留め線（固定行使価格）: 系列の色はデルタ線と同じ、破線＋×で区別。
        # 棒モードでも線で描く（棒を重ねると読めないため）。
        pin_specs: list[tuple[str, str, str]] = []
        if self.pinned_check.isChecked() and self._pin_strikes:
            for series, color, name, shown in (
                ("atm", "#ffffff", "ATM", self.atm_check.isChecked()),
                ("put", "#4bffff", "PUT", self.put_check.isChecked()),
                ("call", "#ff0000", "CALL", self.call_check.isChecked()),
                ("p2", "#9b7bff", "PUT15", self.d002_put_check.isChecked()),
                ("c2", "#ffa500", "CALL08", self.d002_call_check.isChecked()),
            ):
                strike = self._pin_strikes.get(series)
                if shown and strike:
                    pin_specs.append((
                        "d_pin_" + series, color, f"{name} ピン(K={strike})"
                    ))
        fill_alpha: float = self.alpha_spin.value()
        all_values: list[float] = []

        # Every bar of every series goes into one list, sorted by magnitude:
        # the tallest is drawn first and the SHORTEST last, so the bar that is
        # most buried by the others ends up with its fill and its outline on
        # top. Fill and outline are still two passes (zorder 1.5 / 2.5), so no
        # fill can ever wash out an outline.
        # 行使価格が入れ替わった足は枠線を破線にする（株価チャートの iv_item
        # と同じ）。前日比は同一行使価格どうしの差なので、銘柄が入れ替わった
        # 足の段差はIVの動きではない。面の上下はATMの行使価格に乗っている。
        bar_strike_keys: dict[str, str] = {
            "d_atm": "as", "d_put": "ps", "d_call": "cs", "d_level": "as",
            "d_p2": "p2s", "d_c2": "c2s",
        }
        line_mode: bool = self.line_mode_check.isChecked()
        # 1時間足の始まりの足（その時の最初の足）。08:45 や 17:00 のような
        # 立会の始まりも、その時の最初の足なので入る。1H以上の足は全部。
        hour_starts: set[int] = {
            i for i, r in enumerate(rows)
            if i == 0
            or r["dt"].replace(minute=0, second=0, microsecond=0)
            != rows[i - 1]["dt"].replace(minute=0, second=0, microsecond=0)
        }
        bars: list[tuple] = []
        for key, color, label in specs:
            strike_key: str = bar_strike_keys.get(key, "")
            if line_mode:
                # 線: IV時系列チャートと同じ（1.5px、小さな点）。値の無い足は
                # 線を切る。行使価格が入れ替わった足は白抜きの丸で示す。
                xs: list[float] = []
                ys: list[float] = []
                roll_x: list[int] = []
                roll_y: list[float] = []
                # 1時間足の始まりの点は短い太い横棒（株価チャートの iv_item の点と同じ）、
                # それ以外は小さな点。株価チャートの1H足の1本が、ここでは
                # 次の × までの線にあたる。
                hour_x: list[int] = []
                hour_y: list[float] = []
                dot_x: list[int] = []
                dot_y: list[float] = []
                fixed_ref: bool = self.fixed_ref_check.isChecked()
                for i, r in enumerate(rows):
                    # 基準固定 OFF: 基準（前日の引け）が入れ替わる足（毎日17:00）
                    # では、前の基準の最後の点とつながない（0から描き直し）。
                    if (
                        not fixed_ref and i
                        and r.get("ref") is not None
                        and rows[i - 1].get("ref") is not None
                        and r["ref"] != rows[i - 1]["ref"]
                    ):
                        xs.append(i - 0.5)
                        ys.append(float("nan"))
                    xs.append(i)
                    v = r.get(key)
                    if v is None:
                        ys.append(float("nan"))
                        continue
                    ys.append(v)
                    all_values.append(v)
                    if i in hour_starts:
                        hour_x.append(i)
                        hour_y.append(v)
                    else:
                        dot_x.append(i)
                        dot_y.append(v)
                    if strike_key and i:
                        now_s = r.get(strike_key)
                        prev_s = rows[i - 1].get(strike_key)
                        if now_s is not None and prev_s is not None and now_s != prev_s:
                            roll_x.append(i)
                            roll_y.append(v)
                ax_iv.plot(xs, ys, color=color, linewidth=1.5, zorder=2.5)
                if dot_x:
                    ax_iv.plot(
                        dot_x, dot_y, linestyle="none", color=color,
                        marker=".", markersize=3, zorder=2.5,
                    )
                if hour_x:
                    # 株価チャートの iv_item の点と同じ印（短い太い横棒）。
                    # 足の幅に合わせると、本数が多いとき（15m足で200本など）
                    # 1px ほどになって見えないので、画面上の大きさで固定する。
                    ax_iv.plot(
                        hour_x, hour_y, linestyle="none", color=color,
                        marker="_", markersize=9, markeredgewidth=3.0,
                        zorder=2.55,
                    )
                if roll_x:
                    ax_iv.plot(
                        roll_x, roll_y, linestyle="none", marker="o",
                        markersize=5, markerfacecolor="none",
                        markeredgecolor=color, markeredgewidth=1.0, zorder=2.6,
                    )
                continue
            for i, r in enumerate(rows):
                v = r.get(key)
                if v is None:
                    continue
                all_values.append(v)
                now_strike = r.get(strike_key) if strike_key else None
                prev_strike = (
                    rows[i - 1].get(strike_key) if strike_key and i else None
                )
                rolled: bool = (
                    now_strike is not None and prev_strike is not None
                    and now_strike != prev_strike
                )
                bars.append((
                    abs(v),
                    [(i - body_w / 2, 0.0), (i + body_w / 2, 0.0),
                     (i + body_w / 2, v), (i - body_w / 2, v)],
                    to_rgba(color, fill_alpha),
                    to_rgba(color, 1.0),
                    (0.0, (2.2, 1.6)) if rolled else (0.0, None),
                ))

        if bars:
            bars.sort(key=lambda b: b[0], reverse=True)   # 短い棒ほど手前
            verts = [b[1] for b in bars]
            ax_iv.add_collection(PolyCollection(
                verts, facecolors=[b[2] for b in bars],
                edgecolors="none", zorder=1.5,
            ))
            # 枠線は1つのコレクションのままにして、破線かどうかは棒ごとに
            # 渡す。2つに分けると「短い棒ほど手前」の並びが崩れる。
            ax_iv.add_collection(PolyCollection(
                verts, facecolors="none", edgecolors=[b[3] for b in bars],
                linewidths=1.2, linestyles=[b[4] for b in bars], zorder=2.5,
            ))

        # ---- ピン留め線（固定行使価格）
        # IV時系列チャートのピン留め線と同じ見た目（破線＋×）。銘柄は
        # 変わらないので、行使価格変更の印は無い。基準固定OFFで基準が
        # 入れ替わる足では、デルタ線と同じく線を切る。
        for key, color, _label in pin_specs:
            xs = []
            ys = []
            for i, r in enumerate(rows):
                if (
                    not self.fixed_ref_check.isChecked() and i
                    and r.get("ref") is not None
                    and rows[i - 1].get("ref") is not None
                    and r["ref"] != rows[i - 1]["ref"]
                ):
                    xs.append(i - 0.5)
                    ys.append(float("nan"))
                v = r.get(key)
                xs.append(i)
                ys.append(float("nan") if v is None else v)
                if v is not None:
                    all_values.append(v)
            ax_iv.plot(
                xs, ys, color=color, linewidth=1.3, linestyle="--",
                marker="x", markersize=3.5, alpha=0.95, zorder=2.7,
            )

        # ---- ATM ±0.5σ, the same band 株価チャート's iv_item draws
        # atm_iv_daily = ATM IV(年率%) / √252 — one day's implied move — and the
        # band is half of it, so it moves with ATM IV instead of being a fixed
        # level. Drawn as a step line per bar, like iv_item's per-bar segments.
        sigma_x: list[float] = []
        sigma_up: list[float] = []
        sigma_dn: list[float] = []
        for i, r in enumerate(rows):
            if not r.get("atm"):
                continue
            half: float = r["atm"] / (252 ** 0.5) * 0.5
            sigma_x.append(i)
            sigma_up.append(half)
            sigma_dn.append(-half)
        if sigma_x:
            for ys in (sigma_up, sigma_dn):
                ax_iv.plot(
                    sigma_x, ys, color="#ffffff", linewidth=1.0,
                    linestyle="--", alpha=0.75, zorder=3, drawstyle="steps-mid",
                )
            all_values.extend(sigma_up)
            all_values.extend(sigma_dn)
            # Labelled at the LEFT end: at the right edge they fell outside
            # the axes and were clipped by the window.
            ax_iv.annotate(
                "+0.5σ", xy=(sigma_x[0], sigma_up[0]), xytext=(6, 0),
                textcoords="offset points", color="#dddddd", fontsize=8,
                va="center", ha="left", zorder=4,
            )
            ax_iv.annotate(
                "-0.5σ", xy=(sigma_x[0], sigma_dn[0]), xytext=(6, 0),
                textcoords="offset points", color="#dddddd", fontsize=8,
                va="center", ha="left", zorder=4,
            )

        # 0の線: 株価チャートの iv_item と同じ灰色の実線。棒・線（zorder 2.5〜2.7）
        # の上に重ね、Δ0.08 C の黄やσの白い破線と見分けがつくようにする。
        ax_iv.axhline(0, color="#aaaaaa", linewidth=1.5, linestyle="-", zorder=2.8)

        ax_iv.set_axisbelow(True)       # grid stays under the bars
        ax_iv.set_ylabel(f"{diff_label}IV", color="#cccccc", fontsize=10)
        ax_iv.tick_params(labelbottom=False, labelright=True, labelsize=8)
        ax_iv.grid(True, axis="y", alpha=0.12)
        for spine in ("top", "left"):
            ax_iv.spines[spine].set_visible(False)
        ax_iv.legend(
            handles=[
                Line2D([], [], color=c, linewidth=1.5, marker=".",
                       markersize=3, label=lab)
                if line_mode else
                Patch(facecolor=to_rgba(c, fill_alpha), edgecolor=c, label=lab)
                for _k, c, lab in specs
            ] + [
                Line2D([], [], color=c, linewidth=1.3, linestyle="--",
                       marker="x", markersize=3.5, label=lab)
                for _k, c, lab in pin_specs
            ],
            loc="upper left", fontsize=8, framealpha=0.6, ncol=4,
            handlelength=1.2, columnspacing=1.0,
        )

        span: float = max((abs(v) for v in all_values), default=1.0) or 1.0
        lo_v: float = min(all_values, default=0.0)
        hi_v: float = max(all_values, default=0.0)
        ax_iv.set_ylim(min(0.0, lo_v) - span * 0.12, hi_v + span * 0.18)

        # ---- 先物の現在σ（株価チャートの iv_item と同じラベル）
        # 高さはσの値そのもの。PUT/CALL の前日比IVと同じ物差しに並ぶので、
        # どちらが先行しているかを目で比べられる（単位は σ と IVポイントで
        # 違うが、見比べるための置き方）。開始位置は先物パネルの現在値タグ
        # と同じ、右の目盛りの外。軸の外に出たときは端で止めて矢印を足す。
        # 高さは d_sigma_y（σ × IVの1σ）なので、IVのσ帯の同じ段に並ぶ。
        iv_sigma: float | None = self.futures_sigma(rows[-1])
        iv_sigma_y: float | None = rows[-1].get("d_sigma_y")
        if iv_sigma is not None and iv_sigma_y is not None:
            sigma_text: str = f"{iv_sigma:+.2f}"
            sigma_y: float = iv_sigma_y
            iv_y0, iv_y1 = ax_iv.get_ylim()
            if iv_sigma_y > iv_y1:
                sigma_y, sigma_text = iv_y1, f"↑{sigma_text}"
            elif iv_sigma_y < iv_y0:
                sigma_y, sigma_text = iv_y0, f"↓{sigma_text}"
            ax_iv.annotate(
                sigma_text,
                xy=(1.0, sigma_y), xycoords=ax_iv.get_yaxis_transform(),
                xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", color="#ffff00", fontsize=8,
                bbox=dict(boxstyle="square,pad=0.2", fc="#101418", ec="none"),
                annotation_clip=False, zorder=6,
            )

        # ---- 各系列の現在値（先物σのラベルと同じ、右の目盛りの外）
        # 出している系列だけ。高さはその値そのものなので、棒の先端の高さに
        # 並ぶ。札は株価チャートの iv_item と同じ A / P / C / 面。
        iv_tags: dict = {
            "d_atm": "A", "d_put": "P", "d_call": "C", "d_level": "面",
            "d_p2": "P15", "d_c2": "C08", "d_vi": "VI",
            "d_vi_m1": "VI1",
            # ピン留め線は「固」を付けて区別する
            "d_pin_atm": "A固", "d_pin_put": "P固", "d_pin_call": "C固",
            "d_pin_p2": "P15固", "d_pin_c2": "C08固",
        }
        iv_y0, iv_y1 = ax_iv.get_ylim()
        for value_key, color, _label in specs + pin_specs:
            if value_key == "d_sigma_y":
                continue    # 先物σの札は上で出している（σの値で）
            value = rows[-1].get(value_key)
            if value is None:
                continue
            text: str = f"{iv_tags.get(value_key, '')}{value:+.2f}"
            label_y: float = value
            if value > iv_y1:
                label_y, text = iv_y1, f"↑{text}"
            elif value < iv_y0:
                label_y, text = iv_y0, f"↓{text}"
            ax_iv.annotate(
                text,
                xy=(1.0, label_y), xycoords=ax_iv.get_yaxis_transform(),
                xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", color=color, fontsize=8,
                bbox=dict(boxstyle="square,pad=0.2", fc="#101418", ec="none"),
                annotation_clip=False, zorder=6,
            )

        # ±1.0σ 以上の段は、Y軸に収まるときだけ足す（±0.5σ は上で軸に
        # 入れてあるので常に見える）。軸をこれらに合わせて広げることはしない。
        if sigma_x:
            iv_lo, iv_hi = ax_iv.get_ylim()
            for mult in SIGMA_STEPS[1:]:
                for sign in (1.0, -1.0):
                    ys = [
                        r["atm"] / (252 ** 0.5) * mult * sign
                        for r in rows if r.get("atm")
                    ]
                    if min(ys) < iv_lo or max(ys) > iv_hi:
                        continue
                    ax_iv.plot(
                        sigma_x, ys, color="#ffffff", linewidth=1.0,
                        linestyle="--", alpha=0.55, zorder=3,
                        drawstyle="steps-mid",
                    )
                    ax_iv.annotate(
                        f"{sign * mult:+.1f}σ", xy=(sigma_x[0], ys[0]),
                        xytext=(6, 0), textcoords="offset points",
                        color="#dddddd", fontsize=8, va="center", ha="left",
                        zorder=4,
                    )

        # ---- value labels: only the outermost of the three per column
        # Three numbers stacked on overlapping bars is unreadable, but the
        # extreme one is the one being read anyway — so each column gets at
        # most two: the highest positive and the lowest negative, each in its
        # own series colour. Thinned to ~40 labels, dropped entirely once the
        # columns are too narrow for a number.
        y0, y1 = ax_iv.get_ylim()
        pad: float = (y1 - y0) * 0.012
        label_every: int = max(1, math.ceil(n / 40))
        if n <= 240:
            for i, r in enumerate(rows):
                if i % label_every and i != n - 1:
                    continue
                # (高さ, 数字, 色)。先物σだけ高さと数字が違う（数字はσ）。
                vals = [
                    (r[key], r["d_sigma"] if key == "d_sigma_y" else r[key], color)
                    for key, color, _lab in specs + pin_specs
                    if r.get(key) is not None
                ]
                if not vals:
                    continue
                extremes = []
                pos = [t for t in vals if t[0] > 0]
                neg = [t for t in vals if t[0] < 0]
                if pos:
                    extremes.append(max(pos, key=lambda t: t[0]))
                if neg:
                    extremes.append(min(neg, key=lambda t: t[0]))
                for v, shown_v, color in extremes:
                    ax_iv.text(
                        i, v + (pad if v > 0 else -pad), f"{shown_v:+.2f}",
                        ha="center", va="bottom" if v > 0 else "top",
                        color=color, fontsize=7.5, zorder=4,
                    )
        if not specs and not pin_specs:
            ax_iv.text(0.5, 0.5, "系列がすべて非表示です",
                       transform=ax_iv.transAxes, ha="center", va="center",
                       color="#6b7280", fontsize=11)

        # ---- 約定枚数: 買い手が攻めた分を上、売り手が攻めた分を下に
        # 系列と色はIVパネルと同じで、重なりの描き方（塗りは半透明、短い棒を
        # 手前、枠線は全部の塗りの上）も揃えてある。
        if ax_vol is not None:
            vol_specs = [
                (buy_key, sell_key, color, label)
                for buy_key, sell_key, color, label, shown in (
                    ("v_abv", "v_asv", "#ffffff", "ATM", self.atm_check.isChecked()),
                    ("v_pbv", "v_psv", "#4bffff", "PUT Δ0.1", self.put_check.isChecked()),
                    ("v_cbv", "v_csv", "#ff0000", "CALL Δ0.1", self.call_check.isChecked()),
                )
                if shown
            ]
            vol_bars: list[tuple] = []
            vol_values: list[float] = []
            for buy_key, sell_key, color, _label in vol_specs:
                for i, r in enumerate(rows):
                    for key, sign in ((buy_key, 1.0), (sell_key, -1.0)):
                        qty = r.get(key)
                        if not qty:
                            continue
                        value: float = qty * sign
                        vol_values.append(value)
                        vol_bars.append((
                            abs(value),
                            [(i - body_w / 2, 0.0), (i + body_w / 2, 0.0),
                             (i + body_w / 2, value), (i - body_w / 2, value)],
                            to_rgba(color, fill_alpha),
                            to_rgba(color, 1.0),
                        ))

            if vol_bars:
                vol_bars.sort(key=lambda b: b[0], reverse=True)
                vol_verts = [b[1] for b in vol_bars]
                ax_vol.add_collection(PolyCollection(
                    vol_verts, facecolors=[b[2] for b in vol_bars],
                    edgecolors="none", zorder=1.5,
                ))
                ax_vol.add_collection(PolyCollection(
                    vol_verts, facecolors="none",
                    edgecolors=[b[3] for b in vol_bars],
                    linewidths=1.2, zorder=2.5,
                ))
                vol_span: float = max(abs(v) for v in vol_values) or 1.0
                ax_vol.set_ylim(
                    min(vol_values + [0.0]) - vol_span * 0.15,
                    max(vol_values + [0.0]) + vol_span * 0.15,
                )
            else:
                ax_vol.set_ylim(-1.0, 1.0)
                ax_vol.text(
                    0.5, 0.5, "約定枚数の記録なし（記録開始後の足から表示されます）",
                    transform=ax_vol.transAxes, ha="center", va="center",
                    color="#6b7280", fontsize=10,
                )

            ax_vol.axhline(0, color="#888888", linewidth=0.8, zorder=3)
            ax_vol.set_axisbelow(True)
            ax_vol.set_ylabel("約定枚数\n買↑/売↓", color="#cccccc", fontsize=9)
            ax_vol.tick_params(labelbottom=False, labelright=True, labelsize=8)
            ax_vol.grid(True, axis="y", alpha=0.12)
            for spine in ("top", "left"):
                ax_vol.spines[spine].set_visible(False)

        # ---- time axis under the bottom panel
        label_step: int = max(1, math.ceil(n / 14))
        tick_ix: list[int] = [i for i in range(n) if i % label_step == 0 or i == n - 1]
        ax_bottom.set_xticks(tick_ix)
        ax_bottom.set_xticklabels(
            [rows[i]["dt"].strftime("%H:%M") for i in tick_ix],
            color="#9aa3ad", fontsize=8,
        )
        ax_bottom.tick_params(axis="x", labelbottom=True, colors="#9aa3ad", length=3)

        # ---- セッション開始（日中 08:45 / 夜間 17:00）の縦線
        # 株価チャートの市場時間線と同じグレーの破線。棒より後ろ（zorder）
        # なので読みの邪魔にならない。
        #
        # 判定は株価チャートと同じ jpx_session_key。開始時刻ちょうどの足が
        # 無くても（30分足なら 08:45 は 08:30 の足の中、2時間足なら 17:00 は
        # 16:00 の足の中）、立会開始を含む足の手前に引ける。
        prev_session: tuple | None = None
        for i, r in enumerate(rows):
            session: tuple = jpx_session_key(r["dt"])
            if prev_session is not None and session != prev_session:
                # 値のパネル（IV・枚数）には引かない。あちらの縦線は
                # 「基準が入れ替わって棒が0から描き直される位置」だけに
                # して、意味を混ぜない。
                for ax in (ax_fut,):
                    ax.axvline(
                        i - 0.5, color="#646464", linewidth=0.9,
                        linestyle="--", alpha=0.9, zorder=0.6,
                    )
            prev_session = session

        # ---- 週の変わり目の縦線（株価チャートの先物チャートと同じ）
        # ISO週が1本前と変わった最初の足に白の実線。セッションの破線より
        # 明るくして、何週ぶん見ているかを数えられるようにする。
        prev_week: tuple | None = None
        for i, r in enumerate(rows):
            week: tuple = r["dt"].isocalendar()[:2]
            if prev_week is not None and week != prev_week:
                ax_fut.axvline(
                    i - 0.5, color="#ffffff", linewidth=1.6,
                    linestyle="-", alpha=0.75, zorder=0.7,
                )
            prev_week = week

        # 基準が入れ替わった足の区切り線（株価チャートの iv_item と同じ）。
        # 基準固定がOFFのときだけ出る（ONなら全足同じ基準なので変わらない）。
        # セッション線・週線と同じく足と足の境目に引く。
        for i, r in enumerate(rows):
            if not i:
                continue
            reference = r.get("own_ref")
            previous_reference = rows[i - 1].get("own_ref")
            if reference and previous_reference and reference != previous_reference:
                for ax in (panel for panel in (ax_iv, ax_vol) if panel is not None):
                    ax.axvline(
                        i - 0.5, color="#646464", linewidth=0.9,
                        linestyle="--", alpha=0.9, zorder=3.5,
                    )

        # 行使価格変更: 縦線ではなく「前|今」の行使価格ラベル（株価チャートの
        # iv_item と同じ）。前日比は同一行使価格どうしの差なので、銘柄が
        # 入れ替わった足の段差はIVの動きではない。値のラベルと重ならない
        # よう、その外側に置く。
        roll_specs = [
            (value_key, strike_key, color)
            for value_key, strike_key, color, shown in (
                ("d_put", "ps", "#4bffff", self.put_check.isChecked()),
                ("d_call", "cs", "#ff0000", self.call_check.isChecked()),
                ("d_atm", "as", "#ffffff", self.atm_check.isChecked()),
            )
            if shown and show_delta
        ]
        for value_key, strike_key, color in roll_specs:
            for i, r in enumerate(rows):
                if not i:
                    continue
                now_strike = r.get(strike_key)
                prev_strike = rows[i - 1].get(strike_key)
                if not now_strike or not prev_strike or now_strike == prev_strike:
                    continue
                value = r.get(value_key)
                if value is None:
                    continue
                ax_iv.text(
                    i, value + (pad * 2.8 if value >= 0 else -pad * 2.8),
                    f"{prev_strike / 1000:g}|{now_strike / 1000:g}",
                    ha="center", va="bottom" if value >= 0 else "top",
                    color=color, fontsize=7, zorder=4.5,
                )

        ax_fut.set_xlim(-0.8, n - 0.2)

        # one hair-line per panel, moved by the mouse
        for ax in panels:
            line = ax.axvline(0, color="#dddddd", linewidth=0.8, alpha=0.55,
                              visible=False, zorder=5, animated=True)
            self._cursor_lines.append(line)

        # Horizontal crosshair + value tag, per value panel. 判定 row has no
        # meaningful y scale, so it is left out.
        cursor_panels: list[tuple] = [(ax_fut, "price"), (ax_iv, "iv")]
        if ax_vol is not None:
            cursor_panels.append((ax_vol, "vol"))
        for ax, kind in cursor_panels:
            hline = ax.axhline(
                0, color="#dddddd", linewidth=0.8, alpha=0.55,
                visible=False, zorder=5, animated=True,
            )
            tag = ax.text(
                0, 0, "", color="#e8e8e8", fontsize=8.5, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="#12161b",
                          ec="#5a6068", alpha=0.94),
                zorder=6, animated=True, visible=False,
            )
            self._cursor_hlines.append((ax, hline, kind))
            self._cursor_tags.append(tag)

        # …and the read-out that travels with it, like 株価チャート's cursor
        # label: pinned to the top of the futures panel at the cursor's bar,
        # flipping to the left of the line in the right fifth of the window.
        self._cursor_box = ax_fut.text(
            0, 0.985, "",
            transform=ax_fut.get_xaxis_transform(),
            fontsize=8.5, color="#e8e8e8", va="top", ha="left", linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.4", fc="#12161b", ec="#5a6068", alpha=0.94),
            zorder=6, animated=True,
        )
        self._cursor_box.set_visible(False)

        # ---- status line: 最終更新の時刻だけ。前日比（基準日比）や先物のσの
        # 読み出しは出さない。前日IVが取れないときだけ、その旨を添える。
        latest = rows[-1]
        state: str = ""
        if all(
            latest.get(k) is None
            for k in ("d_atm", "d_level", "d_put", "d_call")
        ):
            state = "　前日IVが取得できません（OptionMasterの「前日データ再読込」をお試しください）"
        self.status_label.setText(
            "最終更新: " + datetime.now().strftime("%H:%M:%S") + state
        )

        self.canvas.draw()
        # 図を作り直したのでカーソルも新品（非表示）になっている。ティック
        # 更新のたびに消えないよう、最後の位置へ戻す。
        self._restore_cursor()


class PointFigureChart(QtWidgets.QWidget):
    """点数図（ポイント・アンド・フィギュア） - 先物の値動きだけを追う図。

    時間の軸を持たない。値段が「枠」いくつぶん動いたときだけ箱が積まれ、
    向きが変わるのは逆方向へ「転換」枠ぶん動いたときだけ。上げの列は ×、
    下げの列は ○。時間で埋める足と違って、動かない時間帯が図を食わないので、
    何度も止められた水準（支持・抵抗）がそのまま横並びで残る。

    枠の積み方は高値・安値を使う一般的なやり方（上げの列では先に高値を見て、
    伸びなければ安値で転換を見る。下げの列はその逆）。
    """

    SETTING_FILENAME: str = "point_figure_chart_setting.json"

    # ティックは毎秒何度も来るので、描き直しはこの間隔まで。
    LIVE_REDRAW_MS: int = 1000

    # 表示する列数の上限（古い列から落とす）。
    MAX_COLUMNS: int = 200

    # 重ねるVI: (列の辞書の鍵, 足・ティックの項目名, 名前, 色)。
    # load_prices の並びの4番目以降も、この順でVIが入る。
    _VI_LINES: tuple = (
        ("vi", "n225_vi", "日経VI", IVTimeSeriesChart.VI_COLOR),
        ("vi_m1", "n225_vi_m1", "VI 1限月", IVTimeSeriesChart.VI_M1_COLOR),
    )

    signal_tick: QtCore.Signal = QtCore.Signal(Event)

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.portfolio_name: str = portfolio_name
        self.event_engine: EventEngine = option_engine.event_engine

        self.fig: Figure = Figure(figsize=(14, 8))
        self.canvas: FigureCanvas = FigureCanvas(self.fig)

        self._columns: list[dict] = []      # 描いている列（build_columns の返り）
        # 読み込んだ1分足（時刻, 高値, 安値）。Tick更新のたびに30日ぶんを
        # 読み直すとDBだけで1.4秒かかるので、持ち続けて続きだけ足す。
        self._points: list = []
        self._points_key: tuple = ()
        # σの段の基準。読んだ足のうち一番新しいものの前日終値と ATM日率IV。
        self._sigma_base: float = 0.0
        self._sigma_daily: float = 0.0
        # 直前に描いた図の中身。変わっていなければ描き直さない。
        self._signature: tuple = ()
        self._price_line = None
        self._price_tag = None
        self._box: float = 100.0            # 実際に描いた枠（カーソル表示用）
        self._axes = None
        self._vi_axes = None                # 日経VIを重ねる軸（twinx、目盛りは左）
        self._vi_tags: dict = {}            # {"vi" / "vi_m1": 今の値の札}
        self._tick_price: float = 0.0
        self._tick_vi: dict[str, float] = {"vi": 0.0, "vi_m1": 0.0}
        self._tick_dirty: bool = False
        self._cursor_v = None
        self._cursor_h = None
        self._cursor_tag = None
        self._background = None

        self.init_ui()
        self._load_settings()

    # ------------------------------------------------------------------ UI
    def init_ui(self) -> None:
        self.setWindowTitle("点数図（先物）")
        self.resize(1280, 820)

        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        self.month_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        for chain_symbol in sorted(portfolio.chains.keys()):
            parts: list[str] = chain_symbol.split(".")[0].split("-")
            if len(parts) >= 2:
                self.month_combo.addItem(parts[1])
        self.month_combo.currentTextChanged.connect(self.run_analysis)

        # 枠: 箱1つぶんの値幅。小さいほど細かい動きが残る。
        self.box_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.box_spin.setRange(10, 2000)
        self.box_spin.setSingleStep(10)
        self.box_spin.setValue(200)
        self.box_spin.setSuffix("円")
        self.box_spin.setFixedWidth(85)
        self.box_spin.setToolTip(
            "箱1つぶんの値幅。小さくすると細かい動きまで残り、\n"
            "大きくすると大きな流れだけが残ります。"
        )
        self.box_spin.valueChanged.connect(self.run_analysis)

        # 転換: 何枠ぶん逆に動いたら列を変えるか。3枠が一般的。
        self.reversal_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.reversal_spin.setRange(1, 10)
        self.reversal_spin.setValue(3)
        self.reversal_spin.setSuffix("枠")
        self.reversal_spin.setFixedWidth(70)
        self.reversal_spin.setToolTip(
            "逆方向へ何枠ぶん動いたら列を変えるか。\n"
            "3枠が一般的。大きくすると列が減り、節目だけが残ります。"
        )
        self.reversal_spin.valueChanged.connect(self.run_analysis)

        self.days_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.days_spin.setRange(1, 365)
        self.days_spin.setValue(30)
        self.days_spin.setSuffix("日")
        self.days_spin.setFixedWidth(75)
        self.days_spin.setToolTip("何日ぶんの値動きから作るか")
        self.days_spin.valueChanged.connect(self.run_analysis)

        # 日付の印: 新しい日の最初の箱を、数字（日）に置き換える。
        self.date_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日付")
        self.date_check.setChecked(True)
        self.date_check.setToolTip(
            "新しい日に入った最初の箱を、×／○ ではなく日にちの数字で描きます。\n"
            "時間軸が無い図で、どのあたりが最近かを読むための印です。"
        )
        self.date_check.toggled.connect(self._redraw_only)

        # 週の区切り: 新しい週（月曜始まり）に入った最初の列の手前に縦線。
        self.week_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("週線")
        self.week_check.setChecked(True)
        self.week_check.setToolTip(
            "新しい週（月曜始まり）に入った最初の列の手前に縦線を引き、\n"
            "上にその週の月曜の日付を出します。金曜の夜間は前の週のうちです。"
        )
        self.week_check.toggled.connect(self._redraw_only)

        # 45度線: 直近の底／天井から引く、点数図の標準のトレンドライン。
        self.trend_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("45度線")
        self.trend_check.setChecked(True)
        self.trend_check.setToolTip(
            "点数図の標準のトレンドライン。直近の安値の列の1つ下から右上がりに、\n"
            "直近の高値の列の1つ上から右下がりに、1列=1枠の傾きで引きます。\n"
            "この線を割る／抜けるのが、流れが変わった合図です。\n"
            "傾きは1列=1枠なので、枠を小さくしすぎると線が立ちすぎて\n"
            "すぐ破れます（日経なら枠200〜500円あたりが読みやすい）。"
        )
        self.trend_check.toggled.connect(self._redraw_only)

        # σの段: 今のセッションの 0σ（前日終値）と ±0.5σ 刻み。
        self.sigma_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("σ")
        self.sigma_check.setChecked(True)
        self.sigma_check.setToolTip(
            "今のセッションの 0σ（前日終値）と ±0.5σ 刻みの横線。\n"
            "±nσ = 前日終値 × (1 ± ATM日率IV × n)、"
            "ATM日率IV = ATM IV / √252。\n"
            "Y軸はこれに合わせて広げないので、入らない段は描きません。"
        )
        self.sigma_check.toggled.connect(self._redraw_only)

        # 日経VI: 列ごとの日経VI（その列の終わりの値）を同じ図に重ねる。
        self.vi_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日経VI")
        self.vi_check.setChecked(True)
        self.vi_check.setToolTip(
            "先物分足に記録された日経VI（n225_vi）を、同じ図に列ごとに重ねます。\n"
            "目盛りは左（右は先物の値段）。\n"
            "点数図には時間の軸が無いので、1列に1点（その列が終わった時点の値）。\n"
            "カーソルでは、その列の始まり → 終わりの日経VIを出します。"
        )
        self.vi_check.toggled.connect(self._redraw_only)

        # 1限月だけで計算したVI。日経VI と同じ左の目盛りに重ねる。
        self.vi_m1_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("VI 1限月")
        self.vi_m1_check.setChecked(True)
        self.vi_m1_check.setToolTip(
            "1限月のオプションだけで計算したVI（先物分足の n225_vi_m1）を、\n"
            "日経VI と同じ左の目盛りに重ねます。SQが近いと大きくなり、\n"
            "限月が替わる所で値が飛びます。"
        )
        self.vi_m1_check.toggled.connect(self._redraw_only)

        self.cursor_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("カーソル")
        self.cursor_check.setChecked(True)
        self.cursor_check.toggled.connect(self._on_cursor_toggled)

        self.tick_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Tick更新")
        self.tick_check.setChecked(True)
        self.tick_check.setToolTip(
            "配信されるティックで、一番右の列を伸ばします。\n"
            "枠ぶん動いたときだけ箱が増えるので、普段は何も変わりません。"
        )
        self.tick_check.toggled.connect(self._on_tick_toggled)

        self.refresh_button: QtWidgets.QPushButton = QtWidgets.QPushButton("更新")
        self.refresh_button.clicked.connect(self.run_analysis)

        self.status_label: QtWidgets.QLabel = QtWidgets.QLabel("")

        hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        hbox.addWidget(QtWidgets.QLabel("限月"))
        hbox.addWidget(self.month_combo)
        hbox.addWidget(QtWidgets.QLabel("枠"))
        hbox.addWidget(self.box_spin)
        hbox.addWidget(QtWidgets.QLabel("転換"))
        hbox.addWidget(self.reversal_spin)
        hbox.addWidget(QtWidgets.QLabel("期間"))
        hbox.addWidget(self.days_spin)
        hbox.addWidget(self.date_check)
        hbox.addWidget(self.week_check)
        hbox.addWidget(self.trend_check)
        hbox.addWidget(self.sigma_check)
        hbox.addWidget(self.vi_check)
        hbox.addWidget(self.vi_m1_check)
        hbox.addWidget(self.cursor_check)
        hbox.addWidget(self.tick_check)
        hbox.addWidget(self.refresh_button)
        hbox.addStretch()
        hbox.addWidget(self.status_label)

        vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        vbox.addLayout(hbox)
        # 伸び代は図だけに渡す。これを付けないと、窓を縦に広げたぶんが
        # ツールバーの行に配られて、上に大きな空きができる。
        vbox.addWidget(self.canvas, 1)
        self.setLayout(vbox)

        self._live_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._live_timer.timeout.connect(self._on_live_timer)

        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("axes_leave_event", self._on_mouse_leave)
        self.canvas.mpl_connect("draw_event", self._on_draw)

        self.signal_tick.connect(self._process_tick_event)
        self.event_engine.register(EVENT_TICK, self.signal_tick.emit)

    # -------------------------------------------------------------- 設定
    def _save_settings(self) -> None:
        save_json(self.SETTING_FILENAME, {
            "window_width": self.width(),
            "window_height": self.height(),
            "month": self.month_combo.currentText(),
            "box": self.box_spin.value(),
            "reversal": self.reversal_spin.value(),
            "days": self.days_spin.value(),
            "show_date": self.date_check.isChecked(),
            "show_week": self.week_check.isChecked(),
            "show_trend": self.trend_check.isChecked(),
            "show_sigma": self.sigma_check.isChecked(),
            "show_vi": self.vi_check.isChecked(),
            "show_vi_m1": self.vi_m1_check.isChecked(),
            "show_cursor": self.cursor_check.isChecked(),
            "tick_update": self.tick_check.isChecked(),
        })

    def _load_settings(self) -> None:
        data: dict = load_json(self.SETTING_FILENAME)
        if not data:
            return
        win_w: int = data.get("window_width", 0)
        win_h: int = data.get("window_height", 0)
        if win_w > 0 and win_h > 0:
            self.resize(win_w, win_h)
        month: str = data.get("month", "")
        if month and self.month_combo.findText(month) >= 0:
            self.month_combo.setCurrentText(month)
        self.box_spin.setValue(data.get("box", 200))
        self.reversal_spin.setValue(data.get("reversal", 3))
        self.days_spin.setValue(data.get("days", 30))
        self.date_check.setChecked(data.get("show_date", True))
        self.week_check.setChecked(data.get("show_week", True))
        self.trend_check.setChecked(data.get("show_trend", True))
        self.sigma_check.setChecked(data.get("show_sigma", True))
        self.vi_check.setChecked(data.get("show_vi", True))
        self.vi_m1_check.setChecked(data.get("show_vi_m1", True))
        self.cursor_check.setChecked(data.get("show_cursor", True))
        self.tick_check.setChecked(data.get("tick_update", True))

    # -------------------------------------------------------------- 開閉
    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        if self.tick_check.isChecked():
            self._live_timer.start(self.LIVE_REDRAW_MS)
        self.run_analysis()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._live_timer.stop()
        self._save_settings()
        super().closeEvent(event)

    def _on_tick_toggled(self, checked: bool) -> None:
        if checked and self.isVisible():
            self._live_timer.start(self.LIVE_REDRAW_MS)
        else:
            self._live_timer.stop()

    def _on_cursor_toggled(self, checked: bool) -> None:
        if not checked:
            self._hide_cursor()

    def _process_tick_event(self, event: Event) -> None:
        tick = event.data
        if tick.vt_symbol != f"nk-{self.month_combo.currentText()}.JPX":
            return
        price: float = tick.last_price or 0.0
        if price:
            self._tick_price = price
            self._tick_dirty = True
        # 休場中はオプションの気配が揃わず、アドインの計算する日経VIが壊れる
        # （3 など）。ティックのVIは捨て、分足に記録された最後のVIを使う。
        market_open: bool = self._market_open()
        for key, field, *_rest in self._VI_LINES:
            vi: float = 0.0
            if market_open:
                vi = getattr(tick, field, 0) or 0.0
                if not vi:
                    continue
            if vi != self._tick_vi[key]:
                self._tick_vi[key] = vi
                self._tick_dirty = True

    def _market_open(self) -> bool:
        """立会中か（エントリー判定と同じ: 時刻と KBS の休場モードの両方を見る）。"""
        main_engine = getattr(self.option_engine, "main_engine", None)
        gateway = main_engine.get_gateway("KBS") if main_engine else None
        if gateway is not None and getattr(gateway, "market_closed_mode", False):
            return False
        return jpx_market_open(datetime.now())

    def _on_live_timer(self) -> None:
        if self._tick_dirty:
            self._tick_dirty = False
            self.run_analysis()

    def _redraw_only(self, *_args) -> None:
        self.run_analysis()

    # -------------------------------------------------------------- データ
    def load_prices(self) -> list:
        """(時刻, 高値, 安値, 日経VI, VI 1限月) の並び。最後にその場のティックを足す。

        日経VIは分足に記録された n225_vi（%単位）。無い足は 0。

        30日ぶんの1分足はDBから読むだけで1.4秒かかる。Tick更新で毎秒これを
        走らせるとCPUを食い続けるので、一度読んだぶんは持ち続けて、2回目から
        は「前回の最後より後」だけを読み足す（毎回ほぼ0本）。限月や期間を
        変えたときだけ読み直す。
        """
        month: str = self.month_combo.currentText()
        if not month:
            return []

        end: datetime = datetime.now(DB_TZ)
        days: int = self.days_spin.value()
        start: datetime = end - timedelta(days=days)
        database: BaseDatabase = get_database()
        key: tuple = (month, days)

        if key != self._points_key or not self._points:
            self._points_key = key
            query_start: datetime = start
            self._points = []
            self._sigma_base = self._sigma_daily = 0.0
        else:
            query_start = self._points[-1][0] + timedelta(seconds=1)

        bars: list[BarData] = database.load_bar_data(
            symbol=f"nk-{month}", exchange=Exchange.JPX,
            interval=Interval.MINUTE, start=query_start, end=end,
        )
        for bar in bars:
            if bar.high_price and bar.low_price:
                self._points.append((
                    bar.datetime, bar.high_price, bar.low_price,
                    *(getattr(bar, line[1], 0) or 0.0 for line in self._VI_LINES),
                ))
            # σの基準は一番新しい足のもの（＝今のセッションの前日終値）。
            # 新しい足が無い回は、前に拾った値をそのまま使う。
            if bar.pre_close and bar.atm_iv:
                self._sigma_base = bar.pre_close
                self._sigma_daily = bar.atm_iv / (252 ** 0.5)
        # 期間から外れた古い足を落とす（先頭が範囲内ならそのまま）
        if self._points and self._points[0][0] < start:
            self._points = [p for p in self._points if p[0] >= start]

        if self.tick_check.isChecked() and self._tick_price:
            vis: list[float] = [
                self._tick_vi[line[0]] or next(
                    (p[i] for p in reversed(self._points) if p[i]), 0.0
                )
                for i, line in enumerate(self._VI_LINES, start=3)
            ]
            return self._points + [(end, self._tick_price, self._tick_price, *vis)]
        return self._points

    @staticmethod
    def build_columns(points: list, box: float, reversal: int) -> list:
        """値動きを点数図の列に畳む。

        箱は「index × box 以上、(index+1) × box 未満」の値段の帯。上げの列は
        先に高値で伸びるかを見て、伸びなければ安値で転換を見る（下げの列は
        その逆）。1本の足で伸びと転換の両方は起こさない。

        返すのは {"up": 上げか, "top": 一番上の箱, "bottom": 一番下の箱,
        "start": その列が始まった時刻, "end": 最後に伸びた時刻,
        "vi_start": 列が始まったときの日経VI, "vi_end": その列のあいだで
        最後に見た日経VI（次の列に移る直前の値）} の並び。日経VIが
        記録されていない足しか無ければ 0。VI 1限月 も同じ形で
        "vi_m1_start" / "vi_m1_end" に入る。
        """
        if not points or box <= 0:
            return []

        def index(price: float) -> int:
            return int(math.floor(price / box))

        columns: list = []
        current: dict | None = None

        for dt, high, low, *rest in points:
            vis: dict[str, float] = {
                line[0]: v or 0.0 for line, v in zip(PointFigureChart._VI_LINES, rest)
            }
            new_vis: dict[str, float] = {}      # 新しい列の始まり・終わりのVI
            for line in PointFigureChart._VI_LINES:
                new_vis[f"{line[0]}_start"] = vis.get(line[0], 0.0)
                new_vis[f"{line[0]}_end"] = vis.get(line[0], 0.0)
            hi_ix: int = index(high)
            lo_ix: int = index(low)

            if current is None:
                # 最初の列は上げとして置き、転換が来たらそこで切り替わる
                current = {"up": True, "top": hi_ix, "bottom": hi_ix,
                           "start": dt, "end": dt,
                           **new_vis}
                columns.append(current)
                continue

            if current["up"]:
                if hi_ix > current["top"]:
                    current["top"] = hi_ix
                    current["end"] = dt
                elif lo_ix <= current["top"] - reversal:
                    current = {"up": False, "top": current["top"] - 1,
                               "bottom": lo_ix, "start": dt, "end": dt,
                               **new_vis}
                    columns.append(current)
                    continue
            else:
                if lo_ix < current["bottom"]:
                    current["bottom"] = lo_ix
                    current["end"] = dt
                elif hi_ix >= current["bottom"] + reversal:
                    current = {"up": True, "bottom": current["bottom"] + 1,
                               "top": hi_ix, "start": dt, "end": dt,
                               **new_vis}
                    columns.append(current)
                    continue

            # 伸びても伸びなくても、列が続いているあいだの日経VIは追う
            for vi_key, vi in vis.items():
                if vi:
                    current[f"{vi_key}_end"] = vi
                    if not current[f"{vi_key}_start"]:
                        current[f"{vi_key}_start"] = vi

        # 1箱も積めなかった列は図にならないので落とす
        return [c for c in columns if c["top"] >= c["bottom"]]

    @staticmethod
    def trend_lines(columns: list) -> list:
        """45度線。(開始列, 開始の箱, 終了列, 上げか) の並びで返す。

        点数図の標準の引き方で、安値の列の1つ下から右上がりに、高値の列の
        1つ上から右下がりに、1列=1枠の傾きで引く。意味があるのは「いまも
        破られていない線」なので、右端まで一度も当たらずに届く線だけを残し、
        その中で一番古く（＝一番長く効いている）引けるものを採る。
        """
        if len(columns) < 3:
            return []

        lines: list = []
        last: int = len(columns) - 1

        # 上昇支持線: ○ の列の1つ下から。右端まで一度も割られないもの。
        for i, column in enumerate(columns[:-1]):
            if column["up"]:
                continue
            level: int = column["bottom"] - 1
            if all(
                columns[j]["bottom"] > level + (j - i)
                for j in range(i + 1, last + 1)
            ):
                lines.append((i, level, last, True))
                break               # 一番古いものが、一番長く効いている線

        # 下降抵抗線: × の列の1つ上から。右端まで一度も抜かれないもの。
        for i, column in enumerate(columns[:-1]):
            if not column["up"]:
                continue
            level = column["top"] + 1
            if all(
                columns[j]["top"] < level - (j - i)
                for j in range(i + 1, last + 1)
            ):
                lines.append((i, level, last, False))
                break

        return lines

    # -------------------------------------------------------------- 描画
    def run_analysis(self, *_args) -> None:
        box: float = float(self.box_spin.value())
        reversal: int = self.reversal_spin.value()
        points = self.load_prices()
        columns = self.build_columns(points, box, reversal)
        truncated: bool = len(columns) > self.MAX_COLUMNS
        if truncated:
            columns = columns[-self.MAX_COLUMNS:]
        self._columns = columns
        self._box = box

        # 図を1枚描くのに0.3秒かかる。ティックが来ても箱が増えないことの方が
        # 多いので、並びが前と同じなら描き直さず、現在値だけ差し替える。
        signature: tuple = (
            box, reversal, truncated, len(columns),
            tuple((c["up"], c["top"], c["bottom"]) for c in columns[-2:]),
            self.date_check.isChecked(), self.week_check.isChecked(),
            self.trend_check.isChecked(),
            self.sigma_check.isChecked(), self._sigma_base, self._sigma_daily,
            # 日経VIの線は一番右の点だけが動く。細かい揺れで毎回0.3秒の
            # 描き直しをしないよう 0.1 刻みで見る（札は別に毎回貼り替える）。
            self.vi_check.isChecked(), self.vi_m1_check.isChecked(),
            round(columns[-1]["vi_end"], 1) if columns else 0.0,
            round(columns[-1]["vi_m1_end"], 1) if columns else 0.0,
        )
        if columns and signature == self._signature and self._price_line is not None:
            self._update_price_overlay(columns[-1], box)
            self._update_status(columns[-1], box, reversal)
            return

        self._signature = signature
        self._draw(columns, box, reversal, truncated)

    def _current_price(self, last_column: dict, box: float) -> float:
        """現在値。ティックが無ければ、一番右の列の先端の値段。"""
        if self._tick_price:
            return self._tick_price
        edge: int = last_column["top"] if last_column["up"] else last_column["bottom"]
        return edge * box

    def _update_status(self, last_column: dict, box: float, reversal: int) -> None:
        """一番右の列の様子と、列が変わる値段を出す。

        転換価格は「そこまで来たら次の列に移る」境目。上げの列なら、転換枠
        ぶん下の箱に入った時点なので、その箱の上端を下回ったとき。下げの列は
        その逆で、転換枠ぶん上の箱に届いたとき。現在値との差も添える。
        """
        boxes: int = last_column["top"] - last_column["bottom"] + 1
        price: float = self._current_price(last_column, box)
        if last_column["up"]:
            trigger: float = (last_column["top"] - reversal + 1) * box
        else:
            trigger = (last_column["bottom"] + reversal) * box
        self.status_label.setText(
            f"最終更新: {datetime.now():%H:%M:%S}　"
            f"現在の列: {'×（上げ）' if last_column['up'] else '○（下げ）'} {boxes}箱　"
            f"{last_column['bottom'] * box:,.0f} 〜 {(last_column['top'] + 1) * box:,.0f}　"
            f"転換価格 {trigger:,.0f}円（{trigger - price:+,.0f}円）"
        )

    def _update_price_overlay(self, last_column: dict, box: float) -> None:
        """現在値の線とタグだけを置き直して、図の上に重ねる。

        この2つは animated にしてあるので通常の描画には入らない。カーソルと
        同じ仕掛けで、キャッシュした図の上に貼り付けるだけで済む。
        """
        if self._price_line is None or self._axes is None:
            return
        price: float = self._current_price(last_column, box)
        color: str = "#ff4b4b" if last_column["up"] else "#4bffff"
        self._price_line.set_ydata([price / box, price / box])
        self._price_line.set_color(color)
        self._price_tag.set_text(f"{price:,.0f}")
        self._price_tag.xy = (1.0, price / box)
        self._price_tag.get_bbox_patch().set_facecolor(color)
        for vi_key, tag in self._vi_tags.items():
            vi: float = self._tick_vi[vi_key] or last_column[f"{vi_key}_end"]
            if vi:
                tag.set_text(f"{vi:.2f}")
                tag.xy = (tag.xy[0], vi)
        self._spread_vi_tags()
        self._blit_overlay()

    def _draw(
        self, columns: list, box: float, reversal: int, truncated: bool
    ) -> None:
        self.fig.clear()
        self._cursor_v = self._cursor_h = self._cursor_tag = None
        self._price_line = self._price_tag = None
        self._vi_axes = None
        self._vi_tags = {}
        self._background = None

        w_px: float = max(1.0, self.fig.get_size_inches()[0] * self.fig.dpi)
        h_px: float = max(1.0, self.fig.get_size_inches()[1] * self.fig.dpi)
        # VIは同じ図に重ね、目盛りは左に出す。1点も無い線は出さない。
        vi_on: dict[str, bool] = {
            "vi": self.vi_check.isChecked(), "vi_m1": self.vi_m1_check.isChecked(),
        }
        vi_lines: list[tuple] = [
            line for line in self._VI_LINES
            if vi_on[line[0]] and any(c[f"{line[0]}_end"] for c in columns)
        ]
        show_vi: bool = bool(vi_lines)
        left: float = min(0.08, 52.0 / w_px) if show_vi else min(0.04, 12.0 / w_px)
        bottom_m: float = min(0.10, 30.0 / h_px)
        ax = self.fig.add_axes([
            left, bottom_m,
            1.0 - left - min(0.13, 80.0 / w_px),
            1.0 - bottom_m - min(0.10, 30.0 / h_px),
        ])
        self._axes = ax
        ax.set_facecolor("#000000")

        if not columns:
            ax.text(0.5, 0.5, "データがありません", ha="center", va="center",
                    color="#888888", fontsize=12, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            self.status_label.setText("データなし")
            self.canvas.draw()
            return

        top: int = max(c["top"] for c in columns)
        bottom: int = min(c["bottom"] for c in columns)
        n: int = len(columns)

        up_color: str = "#ff4b4b"
        down_color: str = "#4bffff"

        ax.set_xlim(-1.0, n + 1.0)
        # 印は箱の真ん中（箱番号 + 0.5）に描く。余白もそれに合わせる。
        ax.set_ylim(bottom - 1.0, top + 2.0)
        ax.grid(True, axis="y", alpha=0.10)
        ax.set_axisbelow(True)

        # ---- 日付の印を置く箱（新しい日に入った最初の1箱）
        date_marks: dict = {}
        if self.date_check.isChecked():
            seen: set = set()
            for i, c in enumerate(columns):
                day = c["start"].date()
                if day in seen:
                    continue
                seen.add(day)
                # その列の、その日が始まった側の端に置く
                row: int = c["bottom"] if c["up"] else c["top"]
                date_marks[(i, row)] = f"{day.day}"

        # ---- 週の区切り（新しい週に入った最初の列の手前）
        # 週は月曜始まりの暦の週。金曜夜間（土曜の未明まで）は前の週に入る
        # ので、線は週末の休みのところに来る。列は時刻の幅を持たないので、
        # 週をまたいで伸びた列があれば、その次の列の手前になる。
        if self.week_check.isChecked():
            prev_week = None
            for i, c in enumerate(columns):
                day = c["start"].date()
                week = day - timedelta(days=day.weekday())
                if prev_week is not None and week != prev_week:
                    ax.axvline(
                        i - 0.5, color="#8899aa", linewidth=0.9,
                        linestyle=":", alpha=0.7, zorder=1.5,
                    )
                    ax.annotate(
                        f"{week:%m/%d}〜",
                        xy=(i - 0.5, 1.0), xycoords=ax.get_xaxis_transform(),
                        xytext=(3, -3), textcoords="offset points",
                        color="#8899aa", fontsize=7.5, va="top", ha="left",
                        zorder=4,
                    )
                prev_week = week

        # ---- × と ○
        # 文字で描くと列が増えたときに重くなるので、× は2本の線をまとめて、
        # ○ は円として置く。
        x_segments: list = []
        o_centers: list = []
        r: float = 0.34
        for i, c in enumerate(columns):
            for row in range(c["bottom"], c["top"] + 1):
                if (i, row) in date_marks:
                    continue
                mid: float = row + 0.5          # 箱の真ん中の高さ
                if c["up"]:
                    x_segments.append([(i - r, mid - r), (i + r, mid + r)])
                    x_segments.append([(i - r, mid + r), (i + r, mid - r)])
                else:
                    o_centers.append((i, mid))

        if x_segments:
            ax.add_collection(LineCollection(
                x_segments, colors=up_color, linewidths=1.3, zorder=3,
            ))
        if o_centers:
            # 1つずつ Circle を足すと数百個の artist になって描画が遅い。
            # 大きさを値の単位で持てる EllipseCollection で1つにまとめる。
            ax.add_collection(EllipseCollection(
                widths=r * 2, heights=r * 2, angles=0, units="xy",
                offsets=o_centers, offset_transform=ax.transData,
                facecolors="none", edgecolors=down_color, linewidths=1.3,
                zorder=3,
            ))
        for (i, row), text in date_marks.items():
            ax.text(
                i, row + 0.5, text, ha="center", va="center", fontsize=7.5,
                color="#ffff00", zorder=4,
            )

        # ---- σの段（今のセッションの 0σ と ±0.5σ 刻み）
        # 点数図には時間の軸が無いので、足ごとの階段ではなく1組の横線。
        # 軸に入る段だけを描く（σに合わせてY軸を広げると箱が潰れるため）。
        if self.sigma_check.isChecked() and self._sigma_base and self._sigma_daily:
            y_lo, y_hi = ax.get_ylim()
            base: float = self._sigma_base
            levels: list = [("0σ", base, "#ffff00")]
            for mult in SIGMA_STEPS:
                levels.append((
                    f"+{mult:.1f}σ", base * (1 + self._sigma_daily * mult), up_color,
                ))
                levels.append((
                    f"-{mult:.1f}σ", base * (1 - self._sigma_daily * mult), down_color,
                ))
            for text, price, color in levels:
                y: float = price / box
                if not (y_lo <= y <= y_hi):
                    continue            # 軸の外 → 描かない（軸は広げない）
                ax.axhline(
                    y, color=color, linewidth=0.9, linestyle="--",
                    alpha=0.55 if text != "0σ" else 0.8, zorder=1.5,
                )
                # 段の名前は左（チャートの内側）。右端は最新の列が並ぶので、
                # そこに文字を置くと箱に被る。
                ax.annotate(
                    text,
                    xy=(0.0, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(6, 0), textcoords="offset points",
                    color=color, fontsize=8, va="center", ha="left", zorder=4,
                )
                # 値段は右の目盛り列（軸の外）。裏の目盛りの数字と重なるので
                # 地色を敷いて隠す。現在値のタグとは逆で、地が暗く字が段の色。
                ax.annotate(
                    f"{price:,.0f}",
                    xy=(1.0, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(3, 0), textcoords="offset points",
                    color=color, fontsize=8, va="center", ha="left",
                    bbox=dict(boxstyle="square,pad=0.2", fc="#101418",
                              ec="none"),
                    annotation_clip=False, zorder=4,
                )

        # ---- 45度線
        if self.trend_check.isChecked():
            for start_ix, level, end_ix, up in self.trend_lines(columns):
                span: int = end_ix - start_ix
                end_y: int = level + span if up else level - span
                ax.plot(
                    [start_ix, end_ix], [level + 0.5, end_y + 0.5],
                    color="#ffaa33" if up else "#cc66ff",
                    linewidth=1.2, linestyle="--", alpha=0.9, zorder=2,
                )

        # ---- 現在値
        # ティックごとに動くので animated にして、図とは別に貼り替える。
        last_column = columns[-1]
        last_price: float = self._current_price(last_column, box)
        last_color: str = up_color if last_column["up"] else down_color
        self._price_line = ax.axhline(
            last_price / box, color=last_color, linewidth=0.9, alpha=0.9,
            animated=True, zorder=2.5,
        )
        self._price_tag = ax.annotate(
            f"{last_price:,.0f}",
            xy=(1.0, last_price / box), xycoords=ax.get_yaxis_transform(),
            xytext=(3, 0), textcoords="offset points",
            ha="left", va="center", color="#101418", fontsize=9,
            bbox=dict(boxstyle="square,pad=0.25", fc=last_color, ec="none"),
            annotation_clip=False, animated=True, zorder=6,
        )

        # ---- 軸。Yは箱の番号だが、読むのは値段なので値段で振る。
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel("先物", color="#cccccc", fontsize=10)
        # 目盛りは1,000円刻み。Yの単位は箱の番号なので、1,000円＝1000/枠 箱。
        # 値幅が広くて数字が潰れるときだけ粗くする。
        for yen in (1000, 2000, 5000, 10000, 20000, 50000):
            if (top - bottom + 3) * box / yen <= 45:
                break
        ax.yaxis.set_major_locator(
            matplotlib.ticker.MultipleLocator(yen / box)
        )
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v * box:,.0f}")
        )
        ax.tick_params(labelsize=8, labelright=True, labelleft=False)
        ax.set_xticks([])
        for spine in ("top", "left"):
            ax.spines[spine].set_visible(False)

        if show_vi:
            self._vi_axes = ax.twinx()
            # twinx は元の軸の目盛りを左へ移すので、先物の値段を右に戻す
            ax.yaxis.tick_right()
            ax.tick_params(labelright=True, labelleft=False, left=False)
            self._draw_vi(self._vi_axes, columns, vi_lines)

        ax.set_title(
            f"nk-{self.month_combo.currentText()}   枠 {box:,.0f}円 × 転換 {reversal}枠"
            f"   {n}列" + ("（古い列は省略）" if truncated else ""),
            loc="left", fontsize=9, color="#cccccc", pad=6,
        )

        self._update_status(last_column, box, reversal)

        self.canvas.draw()
        self._blit_overlay()        # 現在値は animated なので別に重ねる

    def _draw_vi(self, vi_ax, columns: list, vi_lines: list) -> None:
        """列ごとのVI（その列の終わりの値）を、同じ図に重ねて描く。

        vi_lines は描く線（_VI_LINES のうち表示中のもの）。vi_ax は先物の図の
        twinx で、X は同じ列の番号、Y だけVIの目盛り（左側、2本で共用）。
        VIが無い列は線を切る。×／○ の邪魔をしないよう細く半透明にする。
        今の値は左の目盛り列に札で出す（ティックで貼り替える）。
        """
        xs: list = list(range(len(columns)))
        valid: list = []
        for key, _field, label, color in vi_lines:
            ys: list = [c[f"{key}_end"] or float("nan") for c in columns]
            vi_ax.plot(
                xs, ys, color=color, linewidth=1.3, alpha=0.75,
                marker="o", markersize=2.5, zorder=2, label=label,
            )
            line_valid: list = [v for v in ys if v == v]
            valid += line_valid
            last_vi: float = self._tick_vi[key] or line_valid[-1]
            self._vi_tags[key] = vi_ax.annotate(
                f"{last_vi:.2f}",
                xy=(0.0, last_vi), xycoords=vi_ax.get_yaxis_transform(),
                xytext=(-3, 0), textcoords="offset points",
                ha="right", va="center", color="#101418", fontsize=8.5,
                bbox=dict(boxstyle="square,pad=0.25", fc=color, ec="none"),
                annotation_clip=False, animated=True, zorder=6,
            )

        lo, hi = min(valid), max(valid)
        pad: float = max(0.5, (hi - lo) * 0.08)
        vi_ax.set_ylim(lo - pad, hi + pad)
        self._spread_vi_tags()

        # 目盛りは左（右は先物の値段）。色は先頭の線に合わせる
        axis_color: str = vi_lines[0][3]
        vi_ax.yaxis.tick_left()
        vi_ax.yaxis.set_label_position("left")
        vi_ax.set_ylabel(
            "・".join(line[2] for line in vi_lines), color=axis_color, fontsize=10
        )
        vi_ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(8))
        vi_ax.tick_params(
            labelsize=8, labelleft=True, labelright=False,
            colors=axis_color, right=False,
        )
        vi_ax.set_xticks([])
        for spine in ("top", "right"):
            vi_ax.spines[spine].set_visible(False)
        vi_ax.spines["left"].set_color(axis_color)
        vi_ax.spines["left"].set_alpha(0.5)

    def _spread_vi_tags(self) -> None:
        """2つのVIの札が重なるほど近いとき、上下に離して両方読めるようにする。"""
        tags: list = sorted(self._vi_tags.values(), key=lambda tag: tag.xy[1])
        for tag in tags:
            tag.set_position((-3, 0))
        if len(tags) < 2 or self._vi_axes is None:
            return
        low, high = tags
        to_px = self._vi_axes.transData.transform
        gap_pt: float = (
            to_px((0, high.xy[1]))[1] - to_px((0, low.xy[1]))[1]
        ) * 72.0 / self.fig.dpi
        need: float = 14.0                      # 札1つの高さ（pt）
        if gap_pt < need:
            shift: float = (need - gap_pt) / 2
            low.set_position((-3, -shift))
            high.set_position((-3, shift))

    # -------------------------------------------------------------- カーソル
    def _on_draw(self, _event) -> None:
        try:
            self._background = self.canvas.copy_from_bbox(self.fig.bbox)
        except Exception:
            self._background = None
            return
        # 窓の大きさを変えたときなど、こちらが頼んでいない描き直しでも
        # 現在値が消えないように貼り直す。描画の最中なので一拍おく。
        QtCore.QTimer.singleShot(0, self._blit_overlay)

    def _init_cursor(self, ax) -> None:
        self._cursor_v = ax.axvline(
            0, color="#888888", linewidth=0.8, animated=True, zorder=7)
        self._cursor_h = ax.axhline(
            0, color="#888888", linewidth=0.8, animated=True, zorder=7)
        self._cursor_tag = ax.text(
            0, 0, "", fontsize=8.5, color="#e8e8e8", va="top", ha="left",
            linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.35", fc="#12161b", ec="#5a6068",
                      alpha=0.94),
            animated=True, zorder=8,
        )
        for artist in (self._cursor_v, self._cursor_h, self._cursor_tag):
            artist.set_visible(False)

    def _on_mouse_move(self, event) -> None:
        ax = self._axes
        if (
            ax is None or not self.cursor_check.isChecked()
            or event.inaxes is None
            or event.inaxes not in (ax, self._vi_axes)
            or not self._columns
        ):
            return
        # 日経VIを重ねている（twinx）と、イベントは上に載った日経VIの軸に
        # 来て ydata も日経VIの単位になる。先物の図の座標に引き直す。
        xdata, ydata = ax.transData.inverted().transform((event.x, event.y))
        if self._cursor_v is None:
            self._init_cursor(ax)

        ix: int = max(0, min(len(self._columns) - 1, int(round(xdata))))
        column = self._columns[ix]
        box: float = self._box
        row: int = int(math.floor(ydata))      # その高さが入る箱

        self._cursor_v.set_xdata([ix, ix])
        self._cursor_h.set_ydata([row + 0.5, row + 0.5])
        lines: list = [
            f"{column['start']:%m/%d %H:%M} 〜 {column['end']:%m/%d %H:%M}",
            f"{'×（上げ）' if column['up'] else '○（下げ）'} "
            f"{column['top'] - column['bottom'] + 1}箱",
            f"列  {column['bottom'] * box:,.0f} 〜 {(column['top'] + 1) * box:,.0f}",
            f"箱  {row * box:,.0f} 〜 {(row + 1) * box:,.0f}",
        ]
        for key, _field, label, _color in self._VI_LINES:
            vi_end: float = column[f"{key}_end"]
            if vi_end:
                vi_start: float = column[f"{key}_start"] or vi_end
                lines.append(
                    f"{label}  {vi_start:.2f} → {vi_end:.2f}（{vi_end - vi_start:+.2f}）"
                )
        x0, x1 = ax.get_xlim()
        on_right: bool = xdata > x0 + (x1 - x0) * 0.8
        self._cursor_tag.set_ha("right" if on_right else "left")
        self._cursor_tag.set_position((
            ix + (-0.6 if on_right else 0.6), ax.get_ylim()[1] - 0.4
        ))
        self._cursor_tag.set_text("\n".join(lines))
        for artist in (self._cursor_v, self._cursor_h, self._cursor_tag):
            artist.set_visible(True)
        self._blit_overlay()

    def _on_mouse_leave(self, _event) -> None:
        self._hide_cursor()

    def _hide_cursor(self) -> None:
        if self._cursor_v is None:
            return
        for artist in (self._cursor_v, self._cursor_h, self._cursor_tag):
            artist.set_visible(False)
        self._blit_overlay()

    def _blit_overlay(self) -> None:
        """図はそのままに、現在値とカーソルだけを上に貼り直す。"""
        if self._background is None or self._axes is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in (
            self._price_line, self._price_tag, *self._vi_tags.values(),
            self._cursor_v, self._cursor_h, self._cursor_tag,
        ):
            if artist is not None and artist.get_visible():
                artist.axes.draw_artist(artist)     # 日経VIの札は twinx の上
        self.canvas.blit(self.fig.bbox)


class SimSetBorderDelegate(QtWidgets.QStyledItemDelegate):
    """建玉の表で、1セットのまとまりを枠線で囲む。

    row_bounds に {行番号: (上端か, 下端か)} を入れておくと、その行の
    セルに上下の線を足す。左右の線は先頭列・最終列に引く。入っていない
    行には何もしないので、セットになっていない行は枠無しのままになる。
    """

    BORDER_COLOR: tuple = (150, 170, 205)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.row_bounds: dict = {}
        self.last_column: int = 0

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)

        bounds = self.row_bounds.get(index.row())
        if bounds is None:
            return
        top_edge, bottom_edge = bounds

        rect = option.rect
        painter.save()
        painter.setPen(QtGui.QPen(QtGui.QColor(*self.BORDER_COLOR), 1))
        if top_edge:
            painter.drawLine(rect.topLeft(), rect.topRight())
        if bottom_edge:
            painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        if index.column() == 0:
            painter.drawLine(rect.topLeft(), rect.bottomLeft())
        if index.column() == self.last_column:
            painter.drawLine(rect.topRight(), rect.bottomRight())
        painter.restore()


class SigmaGapLocator(matplotlib.ticker.AutoLocator):
    """ふつうの目盛りから、σの段の数値と重なるものを抜く（IV推移のY軸用）。

    重なりはピクセルで決まるので、窓の大きさが変わっても描くたびに測り直す。
    """

    MIN_GAP_PT: float = 10.0        # 8pt の数字が上下に重ならない間隔

    def __init__(self, levels: list[float]) -> None:
        super().__init__()
        self.levels: list[float] = levels

    def __call__(self) -> list[float]:
        ticks = super().__call__()
        axes = self.axis.axes
        lo, hi = axes.get_ylim()
        height_pt: float = axes.bbox.height * 72.0 / axes.figure.dpi
        gap: float = self.MIN_GAP_PT * abs(hi - lo) / max(height_pt, 1.0)
        return [v for v in ticks if all(abs(v - y) >= gap for y in self.levels)]


class PayoffDiagramChart(QtWidgets.QWidget):
    """ペイオフ図 - Position payoff diagram with IV adjustment."""

    SETTING_FILENAME: str = "payoff_diagram_setting.json"

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.portfolio_name: str = portfolio_name

        # Simulation positions: list of dicts with live OptionData/UnderlyingData refs
        self.sim_positions: list[dict] = []

        # RSS 約定取込: persistent execution ledger. RSS 約定一覧 is current-day
        # only, so we accumulate every unique fill seen across days/clicks here
        # (deduped by signature) and FIFO-reconstruct positions from the whole
        # ledger — this keeps prior-day opens and lets today's 転売 close them.
        # Each entry: {date, code, name, trade, qty, price, fee, tax, batch}.
        # batch は何回目の取込で入った約定か（1〜）。表のグループ分けに使う。
        self._rss_ledger: list[dict] = []

        # Real-time update timer
        self._update_timer: QtCore.QTimer = QtCore.QTimer()
        self._update_timer.setInterval(1000)
        self._update_timer.timeout.connect(self._on_update_timer)
        self._pending_update: bool = False

        # IV推移タブ: 銘柄ごとの15分足IV（DBから読んだもの）と、描いた中身の
        # 署名（同じなら描き直さない）、カーソル用に描いた系列。
        self._iv_hist_cache: dict[str, dict] = {}
        self._iv_hist_sig: tuple | None = None
        # 損益タブの題名（損益 Δ… IV差）。IV推移タブの図の上にも同じものを出す。
        self._pnl_title: str = ""
        self._iv_hist_title = None
        self._iv_hist_times: list[datetime] = []
        self._iv_hist_series: list[dict] = []
        self._iv_hist_up: list[bool] = []
        self._iv_hist_candles: dict = {}
        self._iv_hist_fut_sigma: dict = {}
        # 形成中の先物15分足の、描画のたびに見たティックの始値・高値・安値。
        # 鍵は（先物, 足の終わりの時刻）。
        self._iv_hist_live_ohlc: dict[tuple, list[float]] = {}
        self._iv_hist_now_dt: datetime | None = None
        self._iv_hist_vline: list = []
        # カーソルを置いた時刻。ライブの描き直しをまたいで縦線とラベルを残し、
        # マウスが止まって IV_HIST_CURSOR_HOLD_MS たったら最新に戻す。
        self._iv_hist_cursor_dt: datetime | None = None
        self._iv_hist_cursor_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._iv_hist_cursor_timer.setSingleShot(True)
        self._iv_hist_cursor_timer.setInterval(self.IV_HIST_CURSOR_HOLD_MS)
        self._iv_hist_cursor_timer.timeout.connect(self._clear_iv_hist_cursor)

        self.init_ui()
        self._load_settings()

    def init_ui(self) -> None:
        self.setWindowTitle("ペイオフ図")
        self.resize(1200, 900)

        # --- Mode selector ---
        self.mode_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.mode_combo.addItems(["ポートフォリオ", "シミュレーション"])
        self.mode_combo.currentIndexChanged.connect(self._toggle_mode)

        # --- Simulation panel (hidden by default) ---
        self.sim_group: QtWidgets.QGroupBox = QtWidgets.QGroupBox("シミュレーション設定")

        # Contract month selector
        self.sim_month_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.sim_month_combo.setFixedWidth(120)
        self.sim_month_combo.currentIndexChanged.connect(self._on_month_changed)

        # Call/Put selector
        self.sim_cp_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.sim_cp_combo.addItems(["コール", "プット"])
        self.sim_cp_combo.currentIndexChanged.connect(self._on_cp_changed)

        # Strike price selector (populated dynamically)
        self.sim_strike_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.sim_strike_combo.setFixedWidth(100)

        # Futures type selector (for mini/large)
        self.sim_futures_type_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.sim_futures_type_combo.addItems(["先物ミニ", "先物ラージ"])

        # 先物はOPと別の限月で建てることがあるので、先物専用の限月を持つ。
        # 中身はOP側と同じ（銘柄の限月一覧）。
        self.sim_futures_month_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.sim_futures_month_combo.setFixedWidth(120)
        self.sim_futures_month_combo.setToolTip(
            "セット追加で建てる先物の限月。OP側の限月とは別に選べます。"
        )

        # セット追加で使うOPの枚数
        self.sim_lots_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.sim_lots_spin.setRange(-999, 999)
        self.sim_lots_spin.setValue(3)

        # セット追加で使う先物の枚数
        self.sim_futures_lots_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.sim_futures_lots_spin.setRange(-999, 999)
        self.sim_futures_lots_spin.setValue(-3)

        # Total P&L label (unrealized: open + enabled)
        self.sim_total_pnl_label: QtWidgets.QLabel = QtWidgets.QLabel("合計損益: ---")
        self.sim_total_pnl_label.setStyleSheet("font-weight: bold; font-size: 13px;")

        # Realized P&L label (closed + enabled)
        self.sim_realized_pnl_label: QtWidgets.QLabel = QtWidgets.QLabel("実現損益: ---")
        self.sim_realized_pnl_label.setStyleSheet("font-weight: bold; font-size: 13px;")

        # Simulation position table (read-only display)
        sim_table_headers: list[str] = [
            "有効", "限月", "種類", "行使価格", "枚数", "建時刻",
            "建値", "現在値", "建IV%", "現在IV%", "IV差分", "先物差", "合計損益", "損益",
            "Δ寄与", "Γ寄与", "Θ寄与", "V寄与",
            "建Δ", "建Γ", "建Θ", "建V",
            "現Δ", "現Γ", "現Θ", "現V",
            "決済済", "決済値", "手数料", "取引手数料(税込)",
        ]
        self.sim_table: QtWidgets.QTableWidget = QtWidgets.QTableWidget(0, len(sim_table_headers))
        self.sim_table.setHorizontalHeaderLabels(sim_table_headers)
        # Keep columns at their content width (don't stretch the last one to
        # fill) so the content can overflow horizontally, and always show both
        # scrollbars — needed for touch scrolling via Remote Desktop, like the
        # 収益 (result) table.
        self.sim_table.horizontalHeader().setStretchLastSection(False)
        self.sim_table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        self.sim_table.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        # 高さは「窓に残っている分」をもらう形にする。最小高さを大きく取ると、
        # 窓がそれより低いときにレイアウトが削れず表が窓からはみ出し、下端の
        # 横スクロールバーが隠れてしまう。縦スクロールバーも、はみ出したぶん
        # まで含めた高さで目盛りを作るため、一番下まで下げても最終行が出ない。
        # ここは潰れない程度（約10行）だけ確保し、残りは stretch に任せる。
        self.sim_table.setMinimumHeight(200)
        # 窓を縦に広げたぶんも建玉の表に回す（これが無いと、増えた高さは
        # 下の収益テーブル（stretch=1）が全部持っていく）。sim_group は
        # right_vbox に stretch=3 で入れてあるので、余白の3/4がここに来る。
        self.sim_table.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        # Reduce cell padding for a tighter layout
        self.sim_table.setStyleSheet(
            "QTableWidget::item { padding: 0px 2px; }"
            "QHeaderView::section { padding: 1px 3px; }"
        )
        self.sim_table.verticalHeader().setDefaultSectionSize(18)
        self.sim_table.horizontalHeader().setDefaultSectionSize(55)
        self.sim_table.horizontalHeader().setMinimumSectionSize(30)
        self.sim_table.itemChanged.connect(self._on_sim_table_item_changed)
        # 選んだオプション行のIVの動きを IV推移 タブに出す
        self.sim_table.itemSelectionChanged.connect(self._on_sim_selection_changed)
        # セット（OP＋先物）を枠線で囲む。枠の範囲は _refresh_sim_table が
        # 合計損益と同じ区切りで入れる。
        self.sim_set_delegate: SimSetBorderDelegate = SimSetBorderDelegate(self.sim_table)
        self.sim_set_delegate.last_column = len(sim_table_headers) - 1
        self.sim_table.setItemDelegate(self.sim_set_delegate)

        preset_d01_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("Δ0.1セット")
        preset_d01_btn.setToolTip(
            "Δ0.1 の2組4本だけを積みます。\n"
            "  Δ0.1 コール買い + 先物売り\n"
            "  Δ0.1 プット買い + 先物買い\n"
            "枚数は左の指定どおりです。"
        )
        preset_d01_btn.clicked.connect(lambda: self._add_sim_preset_set("d01"))
        preset_d01_op_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("Δ0.1 OPのみ")
        preset_d01_op_btn.setToolTip(
            "オプションだけを2本積みます（先物は付けません）。\n"
            "  Δ0.1 コール買い\n"
            "  Δ0.1 プット買い\n"
            "枚数は左のOPの枚数の指定どおりです（既定3枚）。"
        )
        preset_d01_op_btn.clicked.connect(lambda: self._add_sim_preset_set("d01op"))
        preset_d002_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("Δ0.15セット")
        preset_d002_btn.setToolTip(
            "オプションだけを2本積みます（先物は付けません）。\n"
            "  Δ0.08 コール買い ×4\n"
            "  Δ0.15 プット買い ×2"
        )
        preset_d002_btn.clicked.connect(lambda: self._add_sim_preset_set("d002"))
        del_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("行削除")
        del_btn.clicked.connect(self._remove_sim_row)
        rss_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("約定取込(RSS)")
        rss_btn.setToolTip(
            "マーケットスピードII RSS の先物OP約定一覧から建玉を取り込みます。\n"
            "Excel と マーケットスピードII を起動・ログインしておいてください。\n"
            "1回の取込で新しく入った建玉は1グループとして枠で囲み、合計損益を\n"
            "先頭の行に出します。前に取り込んだグループとは混ざりません。"
        )
        rss_btn.clicked.connect(self._import_rss_executions)
        rss_clear_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("RSS履歴クリア")
        rss_clear_btn.setToolTip(
            "RSS約定の累計履歴（建玉ledger）を消去し、RSS取込で作成した行を\n"
            "すべて削除します。新しい期間を始めるときに使用します（手動追加行は残ります）。"
        )
        rss_clear_btn.clicked.connect(self._clear_rss_history)

        sim_param_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        sim_param_hbox.addWidget(QtWidgets.QLabel("限月"))
        sim_param_hbox.addWidget(self.sim_month_combo)
        sim_param_hbox.addWidget(QtWidgets.QLabel("種類"))
        sim_param_hbox.addWidget(self.sim_cp_combo)
        sim_param_hbox.addWidget(QtWidgets.QLabel("行使価格"))
        sim_param_hbox.addWidget(self.sim_strike_combo)
        sim_param_hbox.addWidget(QtWidgets.QLabel("枚数"))
        sim_param_hbox.addWidget(self.sim_lots_spin)
        sim_param_hbox.addWidget(self.sim_futures_type_combo)
        sim_param_hbox.addWidget(QtWidgets.QLabel("限月"))
        sim_param_hbox.addWidget(self.sim_futures_month_combo)
        sim_param_hbox.addWidget(QtWidgets.QLabel("枚数"))
        sim_param_hbox.addWidget(self.sim_futures_lots_spin)
        # RSS履歴クリア on the far left, separated from the frequently-used
        # buttons by the stretch, to avoid an accidental click.
        sim_param_hbox.addWidget(rss_clear_btn)
        sim_param_hbox.addStretch()
        sim_param_hbox.addWidget(preset_d01_btn)
        sim_param_hbox.addWidget(preset_d01_op_btn)
        sim_param_hbox.addWidget(preset_d002_btn)
        sim_param_hbox.addWidget(del_btn)
        sim_param_hbox.addWidget(rss_btn)

        sim_pnl_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        sim_pnl_hbox.addWidget(self.sim_total_pnl_label)
        sim_pnl_hbox.addWidget(self.sim_realized_pnl_label)
        sim_pnl_hbox.addStretch()

        sim_layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        sim_layout.addLayout(sim_param_hbox)
        sim_layout.addLayout(sim_pnl_hbox)
        sim_layout.addWidget(self.sim_table)
        self.sim_group.setLayout(sim_layout)
        self.sim_group.hide()

        # --- Common controls ---
        self.price_range_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.price_range_spin.setSuffix(" pt")
        self.price_range_spin.setMinimum(1000)
        self.price_range_spin.setMaximum(20000)
        self.price_range_spin.setSingleStep(1000)
        self.price_range_spin.setValue(5000)

        self.step_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.step_combo.addItems(["0.5σ", "1.0σ"])
        # Re-run analysis when the price scope / step changes (auto-refresh).
        self.price_range_spin.valueChanged.connect(self._on_scope_changed)
        self.step_combo.currentIndexChanged.connect(self._on_scope_changed)

        self.days_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.days_spin.setSuffix(" 日")
        self.days_spin.setMinimum(0)
        self.days_spin.setMaximum(30)
        self.days_spin.setValue(1)

        self.iv_sensitivity_spin: QtWidgets.QDoubleSpinBox = QtWidgets.QDoubleSpinBox()
        self.iv_sensitivity_spin.setSuffix(" %/0.5σ")
        self.iv_sensitivity_spin.setMinimum(-20.0)
        self.iv_sensitivity_spin.setMaximum(20.0)
        self.iv_sensitivity_spin.setSingleStep(0.1)
        self.iv_sensitivity_spin.setValue(-1.0)
        self.iv_sensitivity_spin.setDecimals(2)

        # Auto-estimate IV感応度 from historical spot-vol regression
        self.iv_auto_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("自動")
        self.iv_auto_btn.setToolTip(
            "過去の ATM IV 日次変化と先物日次変化の回帰から\n"
            "IV感応度 (%IV / +0.5σ) を自動推定します"
        )
        self.iv_auto_btn.clicked.connect(self._auto_iv_sensitivity)

        # Reset IV感応度 to the ATM IV変動値 per +0.5σ (recent 参照日数).
        self.iv_reset_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("ATM既定")
        self.iv_reset_btn.setToolTip(
            "IV感応度を「0.5σ ATM IV変動値 / +0.5σ」に設定します。\n"
            "= 0.5 × 日次ATM IV(%) = 株価チャットのATM 0.5σバンド（≈0.9%/+0.5σ）"
        )
        self.iv_reset_btn.clicked.connect(self._reset_iv_sensitivity)

        # 自動計算の参照日数 と デルタ種別（ポジションに合わせる）
        self.iv_auto_days_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.iv_auto_days_spin.setSuffix(" 日")
        self.iv_auto_days_spin.setMinimum(1)
        self.iv_auto_days_spin.setMaximum(90)
        self.iv_auto_days_spin.setValue(3)
        self.iv_auto_days_spin.setToolTip("自動計算で参照する直近日数")

        self.iv_auto_delta_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.iv_auto_delta_combo.addItems(
            ["Put Δ0.10", "ATM (Δ0.50)", "Call Δ0.10", "全デルタ"]
        )
        self.iv_auto_delta_combo.setToolTip(
            "自動計算で使うIVのデルタ種別（ポジションに合わせて選択）"
        )

        self.show_legs_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("個別ポジション")
        self.show_legs_check.setChecked(True)

        self.show_expiry_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("満期線")
        self.show_expiry_check.setChecked(True)

        button: QtWidgets.QPushButton = QtWidgets.QPushButton("分析実行")
        button.clicked.connect(self.run_analysis)

        # Chart tabs (left side)
        self.chart_tabs: QtWidgets.QTabWidget = QtWidgets.QTabWidget()

        self.pnl_fig: Figure = Figure()
        self.pnl_canvas: FigureCanvas = FigureCanvas(self.pnl_fig)
        self.pnl_ax = self.pnl_fig.add_subplot(111)
        self.chart_tabs.addTab(self.pnl_canvas, "損益")

        self.delta_fig: Figure = Figure()
        self.delta_canvas: FigureCanvas = FigureCanvas(self.delta_fig)
        self.delta_ax = self.delta_fig.add_subplot(111)
        self.chart_tabs.addTab(self.delta_canvas, "Delta")

        self.gamma_fig: Figure = Figure()
        self.gamma_canvas: FigureCanvas = FigureCanvas(self.gamma_fig)
        self.gamma_ax = self.gamma_fig.add_subplot(111)
        self.chart_tabs.addTab(self.gamma_canvas, "Gamma")

        self.theta_fig: Figure = Figure()
        self.theta_canvas: FigureCanvas = FigureCanvas(self.theta_fig)
        self.theta_ax = self.theta_fig.add_subplot(111)
        self.chart_tabs.addTab(self.theta_canvas, "Theta")

        self.vega_fig: Figure = Figure()
        self.vega_canvas: FigureCanvas = FigureCanvas(self.vega_fig)
        self.vega_ax = self.vega_fig.add_subplot(111)
        self.chart_tabs.addTab(self.vega_canvas, "Vega")

        # IV推移: 建玉の表で選んだオプション行の、建時刻からのIVの動き。
        # 見た目はエントリー判定の前日比IVと同じで、0 の基準が「前日の引け」
        # ではなく「建時刻のIV（建IV%）」になる。
        self.iv_hist_widget: QtWidgets.QWidget = QtWidgets.QWidget()
        self.iv_hist_fig: Figure = Figure()
        self.iv_hist_canvas: FigureCanvas = FigureCanvas(self.iv_hist_fig)
        self.iv_hist_label: QtWidgets.QLabel = QtWidgets.QLabel(
            "建玉の表でオプションの行を選ぶと、建時刻からのIVの動きを表示します"
        )
        self.iv_hist_label.setStyleSheet("font-size: 12px;")
        self.iv_hist_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        # 系列が増えると文が長くなる。その長さでタブ（図）が広がらないよう、
        # 幅は周りに合わせ、入りきらない分は折り返す。
        self.iv_hist_label.setWordWrap(True)
        self.iv_hist_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        # 日経VI も同じ図に重ねる。始まりと基準は、選んだ行のうち一番早い建時刻。
        self.iv_hist_vi_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日経VI")
        self.iv_hist_vi_check.setChecked(True)
        self.iv_hist_vi_check.setToolTip(
            "日経VI（先物分足の n225_vi）を重ねます。\n"
            "選んだ行のうち一番早い建時刻から始め、その時刻のVIを0（基準VI）にします。\n"
            "基準固定 ON なら、前日の引けの時点のVIを0にします。"
        )
        self.iv_hist_vi_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 1限月だけのVI。残存が短いと日経VI(30日)は1限月をほとんど含まないので、
        # 1限月の建玉のIVとの逆行はこちらと比べて見る。
        self.iv_hist_vi_m1_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("VI 1限月")
        self.iv_hist_vi_m1_check.setChecked(True)
        self.iv_hist_vi_m1_check.setToolTip(
            "1限月のオプションだけで計算したVI（先物分足の n225_vi_m1）を重ねます。\n"
            "日経VI は30日に補間するので、1限月の残存が7日を切ると1限月の比重は\n"
            "ほぼ0（実質2限月のVI）になります。1限月の建玉はこちらと比べてください。\n"
            "始まりと0の取り方は日経VI と同じ。限月が替わる所では値が飛びます。"
        )
        self.iv_hist_vi_m1_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # VI 1限月から先物の移動分を除いたもの。先物が動くとIVカーブ上の測る
        # 位置がずれてVIが動くので、行使価格ごとのIVの変化だけを見る。
        self.iv_hist_vi_m1_fix_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox(
            "VI1限月固定"
        )
        self.iv_hist_vi_m1_fix_check.setChecked(True)
        self.iv_hist_vi_m1_fix_check.setToolTip(self._iv_hist_vi_fix_tip(m1=True))
        self.iv_hist_vi_m1_fix_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 日経VI から先物の移動分を除いたもの（1限月・2限月のIVから計算）
        self.iv_hist_vi_fix_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("日経VI固定")
        self.iv_hist_vi_fix_check.setChecked(True)
        self.iv_hist_vi_fix_check.setToolTip(self._iv_hist_vi_fix_tip(m1=False))
        self.iv_hist_vi_fix_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 日経VI の回帰トレンド（図の始まりから）と、天井・底の転換の予測方向
        self.iv_hist_vi_trend_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("VI回帰")
        self.iv_hist_vi_trend_check.setChecked(True)
        self.iv_hist_vi_trend_check.setToolTip(
            "日経VI と VI 1限月 に、図の始まりからの曲線の回帰（LOESS: 幅の中の点で重み付き\n"
            "最小二乗）を引きます。曲線の山▼・谷▲が天井・底、最後の点での\n"
            "曲線の傾きが現在のトレンド。表示中のVIの線だけに引きます。"
        )
        self.iv_hist_vi_trend_check.toggled.connect(self._on_iv_hist_vi_toggled)
        self.iv_hist_vi_trend_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.iv_hist_vi_trend_spin.setRange(4, 200)
        self.iv_hist_vi_trend_spin.setValue(8)
        self.iv_hist_vi_trend_spin.setPrefix("幅 ")
        self.iv_hist_vi_trend_spin.setToolTip(
            "VI回帰の曲線で1点ごとに使う点の数（15分足）。\n"
            "小さいほど細かい山・谷を拾い、大きいほど滑らかで大きな流れだけになる。"
        )
        self.iv_hist_vi_trend_spin.valueChanged.connect(self._on_iv_hist_vi_toggled)
        # 描いたプット・コールの線（Δ0.15P/0.08C を含む）にも、VI回帰と同じ
        # 曲線の回帰を引く。幅は VI回帰と共通。
        self.iv_hist_iv_trend_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("IV回帰")
        self.iv_hist_iv_trend_check.setChecked(True)
        self.iv_hist_iv_trend_check.setToolTip(
            "描いたプット・コールの線それぞれに、VI回帰と同じ曲線の回帰\n"
            "（LOESS、白の点線）と天井▼・底▲を引きます。幅は VI回帰と共通。\n"
            "先物σの線にも引きます（先物σ ON のとき。セッションごと、数字は σ）。"
        )
        self.iv_hist_iv_trend_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 先物σ（エントリー判定の前日比IVと同じ）: 先物の前日比(%)を IV の
        # パネルに黄の線で重ねる。高さ = σ × IVの1σ なので ±0.5σ の線に乗る。
        self.iv_hist_fut_sigma_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("先物σ")
        self.iv_hist_fut_sigma_check.setChecked(True)
        self.iv_hist_fut_sigma_check.setToolTip(
            "先物が 0σ（前日終値）から何σ離れているかを、黄の線で重ねます\n"
            "（エントリー判定の前日比IVの先物σと同じ）。高さは σ × IVの1σ\n"
            "（＝先物の前日比%）なので、先物 +0.5σ が IV の +0.5σ の線に乗る。\n"
            "右の札の数字は σ。"
        )
        self.iv_hist_fut_sigma_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 全部の線（選んだコール・プット＋日経VI）がそろって上向きの時間帯を塗る
        self.iv_hist_up_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("全上向き")
        self.iv_hist_up_check.setChecked(True)
        self.iv_hist_up_check.setToolTip(
            "表示中の線（選んだコール・プットと日経VI・VI 1限月）が、すべて N 点前より\n"
            "上がっている時間帯を緑で塗ります。買いの入り・決済の目安に。"
        )
        self.iv_hist_up_check.toggled.connect(self._on_iv_hist_vi_toggled)
        self.iv_hist_up_spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        self.iv_hist_up_spin.setRange(1, 16)
        self.iv_hist_up_spin.setValue(3)
        self.iv_hist_up_spin.setPrefix("N=")
        self.iv_hist_up_spin.setToolTip(
            "上向きの判定: 何点（15分足）前と比べるか。\n"
            "1 は細かく反応、大きいほどノイズに強く遅れる。"
        )
        self.iv_hist_up_spin.valueChanged.connect(self._on_iv_hist_vi_toggled)
        # 今の Δ0.15 プット・Δ0.08 コールのIVを、直近 N セッションの始まりから
        # 重ねる。ONのあいだは図の始まりもそのセッションの始まりにそろえる。
        self.iv_hist_ref_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox(
            "Δ0.15P/0.08C"
        )
        self.iv_hist_ref_check.setChecked(True)
        self.iv_hist_ref_check.setToolTip(
            "今の Δ0.15 プット と Δ0.08 コール のIVを破線で重ねます。\n"
            "始まりは直近 N セッション（日中 08:45 / 夜間 17:00 の開始）前で、\n"
            "その時点のIVを0にします。ONのあいだは図の始まりもそこにそろえます\n"
            "（それより前に建てた行は、そこから後ろだけを出します）。\n"
            "限月は選んだ行の限月（選んでいなければ建玉追加の限月）。"
        )
        self.iv_hist_ref_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 同じく今の Δ0.1 プット・Δ0.1 コール。セッション数は上と共用。
        self.iv_hist_ref01_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox("Δ0.1P/C")
        self.iv_hist_ref01_check.setChecked(False)
        self.iv_hist_ref01_check.setToolTip(
            "今の Δ0.1 プット と Δ0.1 コール のIVを破線で重ねます。\n"
            "始まり・図の始まり・限月は Δ0.15P/0.08C と同じ（セッション数は共用）。"
        )
        self.iv_hist_ref01_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # 上の Δ の線と日経VI だけ、0 をエントリー判定の「基準固定」と同じ前日の引けにする。
        # 選んだ建玉の線は建IVが0のまま。
        self.iv_hist_ref_fixed_check: QtWidgets.QCheckBox = QtWidgets.QCheckBox(
            "基準固定"
        )
        self.iv_hist_ref_fixed_check.setChecked(True)
        self.iv_hist_ref_fixed_check.setToolTip(
            "Δ0.15P/0.08C・Δ0.1P/C の線と日経VI の0の取り方。\n"
            "ON : 前日の引け（＝前日 17:00 のセッション開始時点）の、同じ\n"
            "     行使価格のIV（日経VI はその時点のVI）を0にします\n"
            "     （エントリー判定の前日比IV・基準固定と同じ）。\n"
            "OFF: 線の始まりの値を0にします。\n"
            "建玉の表で選んだ行の線は、どちらでも建IVが0のままです。"
        )
        self.iv_hist_ref_fixed_check.toggled.connect(self._on_iv_hist_vi_toggled)
        # エントリー判定の「セッション開始」と同じ選択肢・同じ見た目の一覧。
        self.iv_hist_ref_sessions_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.iv_hist_ref_sessions_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.iv_hist_ref_sessions_combo.setMinimumContentsLength(3)
        self.iv_hist_ref_sessions_combo.setMinimumWidth(65)
        self.iv_hist_ref_sessions_combo.view().setMinimumWidth(65)
        for count in EntrySignalChart.SESSION_COUNTS:
            self.iv_hist_ref_sessions_combo.addItem(str(count), count)
        self.iv_hist_ref_sessions_combo.setCurrentText("3")
        self.iv_hist_ref_sessions_combo.setToolTip(
            "Δ0.15P/0.08C・Δ0.1P/C の線を何セッション前の始まりから引くか。\n"
            "1 は今（または直近）のセッションの始まりから。"
        )
        self.iv_hist_ref_sessions_combo.currentTextChanged.connect(
            self._on_iv_hist_vi_toggled
        )
        # DBの記録を手で直したとき用。ふだんは最後の足からしか読み直さない。
        self.iv_hist_reload_btn: QtWidgets.QPushButton = QtWidgets.QPushButton("DB更新")
        self.iv_hist_reload_btn.setToolTip(
            "DBの15分足IV・先物分足（日経VI）を始めから読み直して描き直します。\n"
            "DBのオプションの記録を修正・削除したあとに押してください。"
        )
        self.iv_hist_reload_btn.clicked.connect(self._on_iv_hist_reload)
        iv_hist_top: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        iv_hist_top.addWidget(self.iv_hist_label, stretch=1)
        iv_hist_top.addWidget(self.iv_hist_ref_check)
        iv_hist_top.addWidget(self.iv_hist_ref01_check)
        iv_hist_top.addWidget(self.iv_hist_ref_fixed_check)
        iv_hist_top.addWidget(QtWidgets.QLabel("セッション数"))
        iv_hist_top.addWidget(self.iv_hist_ref_sessions_combo)
        iv_hist_top.addWidget(self.iv_hist_up_check)
        iv_hist_top.addWidget(self.iv_hist_up_spin)
        iv_hist_top.addWidget(self.iv_hist_vi_check)
        iv_hist_top.addWidget(self.iv_hist_vi_fix_check)
        iv_hist_top.addWidget(self.iv_hist_vi_m1_check)
        iv_hist_top.addWidget(self.iv_hist_vi_m1_fix_check)
        iv_hist_top.addWidget(self.iv_hist_vi_trend_check)
        iv_hist_top.addWidget(self.iv_hist_vi_trend_spin)
        iv_hist_top.addWidget(self.iv_hist_iv_trend_check)
        iv_hist_top.addWidget(self.iv_hist_fut_sigma_check)
        iv_hist_top.addWidget(self.iv_hist_reload_btn)
        iv_hist_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        iv_hist_vbox.setContentsMargins(0, 0, 0, 0)
        iv_hist_vbox.addLayout(iv_hist_top)
        iv_hist_vbox.addWidget(self.iv_hist_canvas, stretch=1)
        self.iv_hist_widget.setLayout(iv_hist_vbox)
        # 損益のすぐ右に置く
        self.chart_tabs.insertTab(1, self.iv_hist_widget, "IV推移")
        self.iv_hist_canvas.mpl_connect("motion_notify_event", self._on_iv_hist_mouse_move)
        self.iv_hist_canvas.mpl_connect("resize_event", self._on_iv_hist_resize)
        self.chart_tabs.currentChanged.connect(self._on_chart_tab_changed)

        # Crosshair cursor setup — elements are created per-axis after each redraw
        self._cursor_lines: dict[str, tuple] = {}
        self._cursor_texts: dict[str, tuple] = {}
        self._cursor_y_fmts: dict[str, str] = {
            "pnl": ".1f", "delta": ".2f", "gamma": ".6f", "theta": ".1f", "vega": ".2f",
        }
        for canvas in (self.pnl_canvas, self.delta_canvas,
                       self.gamma_canvas, self.theta_canvas, self.vega_canvas):
            canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        # Results table (right side, below settings)
        self.result_table: QtWidgets.QTableWidget = QtWidgets.QTableWidget()
        self.result_table.setAlternatingRowColors(True)

        # --- Right panel: all settings + table ---
        right_panel: QtWidgets.QWidget = QtWidgets.QWidget()
        right_panel.setMaximumWidth(2880)
        right_panel.setMinimumWidth(350)

        # Mode selector
        mode_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        mode_hbox.addWidget(QtWidgets.QLabel("モード"))
        mode_hbox.addWidget(self.mode_combo)
        mode_hbox.addStretch()

        # Common controls — use a form-style grid
        ctrl_grid: QtWidgets.QGridLayout = QtWidgets.QGridLayout()
        ctrl_grid.addWidget(QtWidgets.QLabel("価格範囲"), 0, 0)
        ctrl_grid.addWidget(self.price_range_spin, 0, 1)
        ctrl_grid.addWidget(QtWidgets.QLabel("ステップ"), 0, 2)
        ctrl_grid.addWidget(self.step_combo, 0, 3)
        ctrl_grid.addWidget(QtWidgets.QLabel("日数"), 1, 0)
        ctrl_grid.addWidget(self.days_spin, 1, 1)
        ctrl_grid.addWidget(QtWidgets.QLabel("IV感応度"), 1, 2)
        ctrl_grid.addWidget(self.iv_sensitivity_spin, 1, 3)
        ctrl_grid.addWidget(self.iv_auto_btn, 1, 4)
        ctrl_grid.addWidget(QtWidgets.QLabel("参照日数"), 1, 5)
        ctrl_grid.addWidget(self.iv_auto_days_spin, 1, 6)
        ctrl_grid.addWidget(QtWidgets.QLabel("Δ種別"), 1, 7)
        ctrl_grid.addWidget(self.iv_auto_delta_combo, 1, 8)
        ctrl_grid.addWidget(self.iv_reset_btn, 1, 9)

        btn_hbox: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        btn_hbox.addWidget(self.show_legs_check)
        btn_hbox.addWidget(self.show_expiry_check)
        btn_hbox.addStretch()
        btn_hbox.addWidget(button)

        right_vbox: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        right_vbox.addLayout(mode_hbox)
        right_vbox.addWidget(self.sim_group, stretch=3)
        right_vbox.addLayout(ctrl_grid)
        right_vbox.addLayout(btn_hbox)
        right_vbox.addWidget(self.result_table, stretch=1)
        right_panel.setLayout(right_vbox)

        # --- Main layout: chart (left) | settings+table (right) ---
        self.splitter: QtWidgets.QSplitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.splitter.addWidget(self.chart_tabs)
        self.splitter.addWidget(right_panel)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 6)

        main_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        main_layout.addWidget(self.splitter)
        self.setLayout(main_layout)

    # ------------------------------------------------------------------
    #  Mouse cursor crosshair
    # ------------------------------------------------------------------
    def _init_cursor(self, name: str, ax) -> None:
        """(Re-)create crosshair elements on an axes after it has been redrawn."""
        # Preserve axis limits so the cursor elements don't alter them
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        h_line = ax.axhline(color="gray", linewidth=0.8, linestyle="--", visible=False)
        v_line = ax.axvline(color="gray", linewidth=0.8, linestyle="--", visible=False)
        self._cursor_lines[name] = (h_line, v_line)

        bbox_style = dict(facecolor="black", alpha=0.7, edgecolor="none", pad=3)
        x_text = ax.text(
            xlim[0], ylim[0], "", fontsize=11, color="white", bbox=bbox_style,
            visible=False, transform=ax.transData,
        )
        y_text = ax.text(
            xlim[0], ylim[0], "", fontsize=11, color="white", bbox=bbox_style,
            visible=False, transform=ax.transData,
        )
        self._cursor_texts[name] = (x_text, y_text, self._cursor_y_fmts[name])

        # Restore original limits
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    def _on_mouse_move(self, event) -> None:
        """Show crosshair and x/y labels on mouse hover for all charts."""
        if not event.inaxes:
            for h, v in self._cursor_lines.values():
                h.set_visible(False)
                v.set_visible(False)
            for xt, yt, _ in self._cursor_texts.values():
                xt.set_visible(False)
                yt.set_visible(False)
            for canvas in (self.pnl_canvas, self.delta_canvas,
                           self.gamma_canvas, self.theta_canvas,
                           self.vega_canvas):
                canvas.draw_idle()
            return

        ax = event.inaxes
        x, y = event.xdata, event.ydata

        # Find which chart this event belongs to
        name_map = {
            id(self.pnl_ax): ("pnl", self.pnl_canvas),
            id(self.delta_ax): ("delta", self.delta_canvas),
            id(self.gamma_ax): ("gamma", self.gamma_canvas),
            id(self.theta_ax): ("theta", self.theta_canvas),
            id(self.vega_ax): ("vega", self.vega_canvas),
        }
        match = name_map.get(id(ax))
        if not match:
            return
        name, canvas = match

        if name not in self._cursor_lines:
            return

        h_line, v_line = self._cursor_lines[name]
        x_text, y_text, y_fmt = self._cursor_texts[name]

        h_line.set_ydata([y, y])
        v_line.set_xdata([x, x])
        h_line.set_visible(True)
        v_line.set_visible(True)

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        x_text.set_position((x, ylim[0]))
        x_text.set_text(f"{x:.0f}")
        x_text.set_ha("center")
        x_text.set_va("top")
        x_text.set_visible(True)

        y_text.set_position((xlim[0], y))
        y_text.set_text(f"{y:{y_fmt}}")
        y_text.set_ha("left")
        y_text.set_va("center")
        y_text.set_visible(True)

        canvas.draw_idle()

    # ------------------------------------------------------------------
    #  Save / Load settings
    # ------------------------------------------------------------------
    def _save_settings(self) -> None:
        """Save all settings and simulation positions to JSON."""
        sim_positions_data: list[dict] = []
        for pos in self.sim_positions:
            sim_positions_data.append({
                "vt_symbol": pos.get("vt_symbol", ""),
                "chain_symbol": pos["chain_symbol"],
                "kind": pos["kind"],
                "cp": pos["cp"],
                "strike": pos["strike"],
                "lots": pos["lots"],
                "entry_price": pos["entry_price"],
                "entry_iv": pos["entry_iv"],
                "entry_underlying": pos.get("entry_underlying", 0),
                "entry_futures_price": pos.get("entry_futures_price", 0.0),
                "set_id": pos.get("set_id", ""),
                "rss_entry_dt": pos.get("rss_entry_dt", ""),
                "entry_tte": pos.get("entry_tte", 0),
                "entry_time": pos.get("entry_time", ""),
                "entry_delta": pos.get("entry_delta", 0),
                "entry_gamma": pos.get("entry_gamma", 0),
                "entry_theta": pos.get("entry_theta", 0),
                "entry_vega": pos.get("entry_vega", 0),
                "size": pos["size"],
                "futures_multiplier": pos.get("futures_multiplier", 1.0),
                "enabled": pos.get("enabled", True),
                "closed": pos.get("closed", False),
                "close_price": pos.get("close_price", 0.0),
                "manual_price": pos.get("manual_price", 0.0),
                "label": pos["label"],
                "fee": pos.get("fee", 0.0),
                "rss_imported": pos.get("rss_imported", False),
                "rss_batch": pos.get("rss_batch", 0),
            })

        data: dict = {
            "mode": self.mode_combo.currentIndex(),
            "sim_positions": sim_positions_data,
            "price_range": self.price_range_spin.value(),
            "step": self.step_combo.currentText(),
            "days": self.days_spin.value(),
            "iv_sensitivity": self.iv_sensitivity_spin.value(),
            "iv_auto_days": self.iv_auto_days_spin.value(),
            "iv_auto_delta": self.iv_auto_delta_combo.currentText(),
            "show_legs": self.show_legs_check.isChecked(),
            "show_expiry": self.show_expiry_check.isChecked(),
            "iv_hist_defaults_ver": self.IV_HIST_DEFAULTS_VER,
            "iv_hist_show_vi": self.iv_hist_vi_check.isChecked(),
            "iv_hist_show_vi_m1": self.iv_hist_vi_m1_check.isChecked(),
            "iv_hist_show_vi_m1_fix": self.iv_hist_vi_m1_fix_check.isChecked(),
            "iv_hist_show_vi_fix": self.iv_hist_vi_fix_check.isChecked(),
            "iv_hist_show_vi_trend": self.iv_hist_vi_trend_check.isChecked(),
            "iv_hist_vi_trend_width": self.iv_hist_vi_trend_spin.value(),
            "iv_hist_show_iv_trend": self.iv_hist_iv_trend_check.isChecked(),
            "iv_hist_show_fut_sigma": self.iv_hist_fut_sigma_check.isChecked(),
            "iv_hist_show_up": self.iv_hist_up_check.isChecked(),
            "iv_hist_up_n": self.iv_hist_up_spin.value(),
            "iv_hist_show_ref": self.iv_hist_ref_check.isChecked(),
            "iv_hist_show_ref01": self.iv_hist_ref01_check.isChecked(),
            "iv_hist_ref_fixed": self.iv_hist_ref_fixed_check.isChecked(),
            "iv_hist_ref_sessions": self.iv_hist_ref_sessions_combo.currentData(),
            "window_width": self.width(),
            "window_height": self.height(),
            "splitter_sizes": self.splitter.sizes(),
            "rss_ledger": self._rss_ledger,
        }
        save_json(self.SETTING_FILENAME, data)

    def _load_settings(self) -> None:
        """Restore settings and simulation positions from JSON."""
        data: dict = load_json(self.SETTING_FILENAME)
        if not data:
            return

        self.mode_combo.setCurrentIndex(data.get("mode", 0))
        self.price_range_spin.setValue(data.get("price_range", 5000))
        self.days_spin.setValue(data.get("days", 1))
        self.iv_sensitivity_spin.setValue(data.get("iv_sensitivity", -1.0))
        self.iv_auto_days_spin.setValue(data.get("iv_auto_days", 3))
        _auto_delta = data.get("iv_auto_delta", "")
        _adi = self.iv_auto_delta_combo.findText(_auto_delta)
        if _adi >= 0:
            self.iv_auto_delta_combo.setCurrentIndex(_adi)
        self.show_legs_check.setChecked(data.get("show_legs", True))
        self.show_expiry_check.setChecked(data.get("show_expiry", True))
        # 既定値を変えたあとの最初の起動だけ、変えた項目の保存値を捨てて新しい
        # 既定値にする（保存し直したあとは、選んだ値がそのまま残る）。
        defaults_ver: int = data.get("iv_hist_defaults_ver", 1)
        if defaults_ver < 2:
            data.pop("iv_hist_vi_trend_width", None)
        if defaults_ver < 3:
            for key in (
                "iv_hist_show_ref", "iv_hist_show_ref01",
                "iv_hist_ref_fixed", "iv_hist_ref_sessions",
            ):
                data.pop(key, None)
        if defaults_ver < 4:
            data.pop("iv_hist_up_n", None)
        self.iv_hist_vi_check.blockSignals(True)
        self.iv_hist_vi_check.setChecked(data.get("iv_hist_show_vi", True))
        self.iv_hist_vi_check.blockSignals(False)
        self.iv_hist_vi_m1_check.blockSignals(True)
        self.iv_hist_vi_m1_check.setChecked(data.get("iv_hist_show_vi_m1", True))
        self.iv_hist_vi_m1_check.blockSignals(False)
        self.iv_hist_vi_m1_fix_check.blockSignals(True)
        self.iv_hist_vi_m1_fix_check.setChecked(data.get("iv_hist_show_vi_m1_fix", True))
        self.iv_hist_vi_m1_fix_check.blockSignals(False)
        self.iv_hist_vi_fix_check.blockSignals(True)
        self.iv_hist_vi_fix_check.setChecked(data.get("iv_hist_show_vi_fix", True))
        self.iv_hist_vi_fix_check.blockSignals(False)
        self.iv_hist_vi_trend_check.blockSignals(True)
        self.iv_hist_vi_trend_check.setChecked(data.get("iv_hist_show_vi_trend", True))
        self.iv_hist_vi_trend_check.blockSignals(False)
        self.iv_hist_vi_trend_spin.blockSignals(True)
        self.iv_hist_vi_trend_spin.setValue(int(data.get("iv_hist_vi_trend_width", 8)))
        self.iv_hist_vi_trend_spin.blockSignals(False)
        self.iv_hist_iv_trend_check.blockSignals(True)
        self.iv_hist_iv_trend_check.setChecked(data.get("iv_hist_show_iv_trend", True))
        self.iv_hist_iv_trend_check.blockSignals(False)
        self.iv_hist_fut_sigma_check.blockSignals(True)
        self.iv_hist_fut_sigma_check.setChecked(data.get("iv_hist_show_fut_sigma", True))
        self.iv_hist_fut_sigma_check.blockSignals(False)
        self.iv_hist_up_check.blockSignals(True)
        self.iv_hist_up_check.setChecked(data.get("iv_hist_show_up", True))
        self.iv_hist_up_check.blockSignals(False)
        self.iv_hist_up_spin.blockSignals(True)
        self.iv_hist_up_spin.setValue(int(data.get("iv_hist_up_n", 3)))
        self.iv_hist_up_spin.blockSignals(False)
        self.iv_hist_ref_check.blockSignals(True)
        self.iv_hist_ref_check.setChecked(data.get("iv_hist_show_ref", True))
        self.iv_hist_ref_check.blockSignals(False)
        self.iv_hist_ref01_check.blockSignals(True)
        self.iv_hist_ref01_check.setChecked(data.get("iv_hist_show_ref01", False))
        self.iv_hist_ref01_check.blockSignals(False)
        self.iv_hist_ref_fixed_check.blockSignals(True)
        self.iv_hist_ref_fixed_check.setChecked(data.get("iv_hist_ref_fixed", True))
        self.iv_hist_ref_fixed_check.blockSignals(False)
        # 以前の入力欄では一覧に無い数も選べた。近い方に寄せる。
        ref_sessions: int = int(data.get("iv_hist_ref_sessions", 3))
        ref_sessions = min(
            EntrySignalChart.SESSION_COUNTS, key=lambda c: abs(c - ref_sessions)
        )
        self.iv_hist_ref_sessions_combo.blockSignals(True)
        self.iv_hist_ref_sessions_combo.setCurrentText(str(ref_sessions))
        self.iv_hist_ref_sessions_combo.blockSignals(False)

        # Restore RSS execution ledger
        self._rss_ledger = list(data.get("rss_ledger", []))

        # Restore window size
        win_w: int = data.get("window_width", 0)
        win_h: int = data.get("window_height", 0)
        if win_w > 0 and win_h > 0:
            self.resize(win_w, win_h)

        # Restore splitter sizes
        splitter_sizes = data.get("splitter_sizes", [])
        if splitter_sizes and len(splitter_sizes) == self.splitter.count():
            self.splitter.setSizes([int(s) for s in splitter_sizes])

        step_text: str = data.get("step", "0.5σ")
        idx: int = self.step_combo.findText(step_text)
        if idx >= 0:
            self.step_combo.setCurrentIndex(idx)

        # Restore simulation positions (reconnect to live data)
        for pos_data in data.get("sim_positions", []):
            # Skip old-format entries that lack required keys
            if "kind" not in pos_data:
                continue

            vt_symbol: str = pos_data.get("vt_symbol", "")
            instrument = self.option_engine.get_instrument(vt_symbol) if vt_symbol else None

            opt_data = None
            und_data = None
            if pos_data["kind"] == "futures":
                if isinstance(instrument, UnderlyingData):
                    und_data = instrument
            else:
                if isinstance(instrument, OptionData):
                    opt_data = instrument

            self.sim_positions.append({
                "option_data": opt_data,
                "underlying_data": und_data,
                "chain_symbol": pos_data["chain_symbol"],
                "kind": pos_data["kind"],
                "cp": pos_data["cp"],
                "strike": pos_data["strike"],
                "lots": pos_data["lots"],
                "entry_price": pos_data["entry_price"],
                "entry_iv": pos_data["entry_iv"],
                "entry_underlying": pos_data.get("entry_underlying", 0),
                "entry_futures_price": pos_data.get("entry_futures_price", 0.0),
                "set_id": pos_data.get("set_id", ""),
                "rss_entry_dt": pos_data.get("rss_entry_dt", ""),
                "entry_tte": pos_data.get("entry_tte", 0),
                "entry_time": pos_data.get("entry_time", ""),
                "entry_delta": pos_data.get("entry_delta", 0),
                "entry_gamma": pos_data.get("entry_gamma", 0),
                "entry_theta": pos_data.get("entry_theta", 0),
                "entry_vega": pos_data.get("entry_vega", 0),
                "size": pos_data["size"],
                "futures_multiplier": pos_data.get("futures_multiplier", 1.0),
                "enabled": pos_data.get("enabled", True),
                "closed": pos_data.get("closed", False),
                "close_price": pos_data.get("close_price", 0.0),
                "manual_price": pos_data.get("manual_price", 0.0),
                "label": pos_data["label"],
                "vt_symbol": vt_symbol,
                "fee": pos_data.get("fee", 0.0),
                "rss_imported": pos_data.get("rss_imported", False),
                "rss_batch": pos_data.get("rss_batch", 0),
            })

        if self.sim_positions:
            self._refresh_sim_table()
        self._toggle_mode()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Auto-save settings and stop timer when the window is closed."""
        self._update_timer.stop()
        self._save_settings()
        super().closeEvent(event)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Restart the auto-refresh timer and refresh tables when reopened."""
        super().showEvent(event)
        if self.mode_combo.currentIndex() == 1:
            self._check_rss_on_open()
            if self.sim_positions:
                self._refresh_sim_table()
                self._run_sim_analysis()
            if not self._update_timer.isActive():
                self._update_timer.start()

    # ------------------------------------------------------------------
    #  Simulation panel helpers
    # ------------------------------------------------------------------
    def _toggle_mode(self) -> None:
        is_sim: bool = self.mode_combo.currentIndex() == 1
        self.sim_group.setVisible(is_sim)
        if is_sim:
            self._populate_months()
            self._update_timer.start()
        else:
            self._update_timer.stop()

    def _populate_months(self) -> None:
        """Populate contract month combo from available chains."""
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        chain_symbols: list[str] = sorted(portfolio.chains.keys())

        # OP用と先物用の2つ。選び直しの手間を増やさないよう、入れ替えの前の
        # 選択は覚えておいて、まだ残っていればそのまま戻す。
        for combo in (self.sim_month_combo, self.sim_futures_month_combo):
            combo.blockSignals(True)
            current: str = combo.currentData() or ""
            combo.clear()
            for cs in chain_symbols:
                combo.addItem(cs.split(".")[0], cs)
            if current:
                idx = combo.findData(current)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        self._populate_strikes()

    def _on_month_changed(self) -> None:
        self._populate_strikes()

    def _on_cp_changed(self) -> None:
        # コール買いなら先物売り、プット買いなら先物買いが基本の組み方なので、
        # 種類を選んだ時点で先物の枚数をその向きの既定に寄せる（手で直せる）。
        spin = getattr(self, "sim_futures_lots_spin", None)
        if spin is not None:
            spin.setValue(3 if self.sim_cp_combo.currentText() == "プット" else -3)
        self._populate_strikes()

    def _populate_strikes(self) -> None:
        """Fill strike combo from the selected chain."""
        self.sim_strike_combo.clear()
        chain_symbol: str = self.sim_month_combo.currentData()
        if not chain_symbol:
            return
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        chain: ChainData | None = portfolio.chains.get(chain_symbol)
        if not chain:
            return
        is_call: bool = self.sim_cp_combo.currentText() == "コール"
        options_dict = chain.calls if is_call else chain.puts
        for index in chain.indexes:
            option = options_dict.get(index)
            if option:
                self.sim_strike_combo.addItem(str(int(option.strike_price)), index)

    # セット追加ボタンの種類 → 見出し（警告ダイアログとログで使う）
    PRESET_TITLES: dict = {
        "all": "セット追加",
        "d01": "Δ0.1セット",
        "d01op": "Δ0.1 OPのみ",
        "d002": "Δ0.15セット",
    }

    @staticmethod
    def _make_option_position(
        chain_symbol: str, option: OptionData, lots: int
    ) -> dict:
        """オプション建玉1本ぶんの辞書。セット追加で使う。"""
        cp_str: str = "C" if option.option_type > 0 else "P"
        entry_underlying: float = option.underlying.mid_price if option.underlying else 0
        return {
            # 先物を付けないOP単独の建玉でも 先物差 を出せるよう、建てた時点の
            # 先物価格（このOPの原資産＝同じ限月の先物）を持っておく。
            "entry_futures_price": PayoffDiagramChart._option_futures_price(option),
            "option_data": option,
            "underlying_data": None,
            "chain_symbol": chain_symbol,
            "kind": "option",
            "cp": option.option_type,
            "strike": option.strike_price,
            "lots": lots,
            "entry_price": option.mid_price,
            "entry_iv": option.mid_impv,
            "entry_underlying": entry_underlying,
            "entry_tte": option.time_to_expiry,
            "entry_time": datetime.now().isoformat(),
            "entry_delta": option.theo_delta,
            "entry_gamma": option.theo_gamma,
            "entry_theta": option.theo_theta,
            "entry_vega": option.theo_vega,
            "size": option.size,
            "label": f"{cp_str}{option.strike_price:.0f}",
            "vt_symbol": option.vt_symbol,
            "enabled": True,
            "closed": False,
            "close_price": 0.0,
        }

    @staticmethod
    def _make_futures_position(
        chain_symbol: str, underlying: UnderlyingData, lots: int,
        futures_type: str
    ) -> dict:
        """先物建玉1本ぶんの辞書。セット追加で使う。"""
        futures_multiplier: float = 0.1 if futures_type == "先物ミニ" else 1.0
        return {
            "option_data": None,
            "underlying_data": underlying,
            "chain_symbol": chain_symbol,
            "kind": "futures",
            "cp": 0,
            "strike": 0,
            "lots": lots,
            "entry_price": underlying.mid_price,
            "entry_iv": 0,
            "entry_underlying": underlying.mid_price,
            "entry_tte": 0,
            "entry_time": datetime.now().isoformat(),
            "entry_delta": underlying.size * futures_multiplier,
            "entry_gamma": 0,
            "entry_theta": 0,
            "entry_vega": 0,
            "size": underlying.size,
            "futures_multiplier": futures_multiplier,
            "label": f"{futures_type} {chain_symbol.split('.')[0]}",
            "vt_symbol": underlying.vt_symbol,
            "enabled": True,
            "closed": False,
            "close_price": 0.0,
        }

    def _add_sim_preset_set(self, kind: str = "all") -> None:
        """「OP買い＋先物」の組をまとめて積む。

        組み方（kind="all" なら4組8本）:
          Δ0.1  コール買い ×n   + 先物 売り ×n
          Δ0.1  プット買い ×n   + 先物 買い ×n
          Δ0.08 コール買い ×N   + 先物 売り ×n
          Δ0.15 プット買い ×N   + 先物 買い ×n

        kind が "d01" なら上の2組だけを積む。

        kind が "d01op"（Δ0.1 OPのみ）なら先物は付けず、Δ0.1 のコール・プットを
        n 枚ずつ積む。

        kind が "d002"（Δ0.15セット）なら先物は付けず、OPだけを固定枚数で積む:
          Δ0.08 コール買い ×4
          Δ0.15 プット買い ×2

        n は 枚数 の指定（OP側・先物側とも絶対値）。Δ0.15P/0.08C の N だけは、
        先物 n 枚ぶんのデルタを打ち消す枚数を実デルタから出す:

            N = round(先物のデルタ合計 / OP1枚のデルタ)

        Δ0.15P/0.08C は板が薄くデルタが日々変わるので、固定枚数ではなくその場の
        デルタから計算する。
        """
        title: str = self.PRESET_TITLES.get(kind, "セット追加")
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        op_symbol: str = self.sim_month_combo.currentData() or ""
        fut_symbol: str = self.sim_futures_month_combo.currentData() or op_symbol
        op_chain: ChainData | None = portfolio.chains.get(op_symbol)
        fut_chain: ChainData | None = portfolio.chains.get(fut_symbol)
        if not op_chain or not fut_chain or not fut_chain.underlying:
            self._warn_preset(title, "限月の銘柄が揃っていません")
            return

        underlying: UnderlyingData = fut_chain.underlying
        futures_type: str = self.sim_futures_type_combo.currentText()
        lots: int = abs(self.sim_lots_spin.value()) or 3
        fut_lots: int = abs(self.sim_futures_lots_spin.value()) or 3
        futures_delta: float = (
            underlying.size * (0.1 if futures_type == "先物ミニ" else 1.0) * fut_lots
        )

        # 行使価格 → OptionData。チェーンが持っているΔ0.1／Δ0.15P/0.08Cの行使価格から引く。
        calls: dict = {o.strike_price: o for o in op_chain.calls.values()}
        puts: dict = {o.strike_price: o for o in op_chain.puts.values()}

        # (組, 名前, 行使価格, 表から引く辞書, 先物の向き, 枚数の決め方)
        plan: list = [
            ("d01", "Δ0.1 コール", op_chain.eris_c_strike, calls, -1, None),
            ("d01", "Δ0.1 プット", op_chain.eris_p_strike, puts, +1, None),
            ("d002", "Δ0.08 コール", op_chain.delta002_c_strike, calls, -1, futures_delta),
            ("d002", "Δ0.15 プット", op_chain.delta002_p_strike, puts, +1, futures_delta),
        ]
        if kind == "d01op":
            # Δ0.1 OPのみ: Δ0.1 のコール・プットを OP の枚数ずつ。先物は付けない。
            self._add_sim_option_only_set(title, op_symbol, [
                ("Δ0.1 コール", op_chain.eris_c_strike, calls, lots),
                ("Δ0.1 プット", op_chain.eris_p_strike, puts, lots),
            ])
            return
        if kind == "d002":
            # Δ0.15セット: OPだけ、固定枚数（コール4枚・プット2枚）。先物は付けない。
            self._add_sim_option_only_set(title, op_symbol, [
                ("Δ0.08 コール", op_chain.delta002_c_strike, calls, 4),
                ("Δ0.15 プット", op_chain.delta002_p_strike, puts, 2),
            ])
            return
        if kind != "all":
            plan = [row for row in plan if row[0] == kind]

        rows: list = []
        notes: list = []
        for _group, name, strike, table, side, hedge in plan:
            option = table.get(strike) if strike else None
            if option is None:
                notes.append(f"{name}: 行使価格が取れません")
                continue
            if hedge is None:
                op_lots: int = lots
            else:
                per_lot: float = abs(option.theo_delta or 0.0)
                if per_lot <= 0:
                    notes.append(f"{name}: デルタが0なので枚数を出せません")
                    continue
                op_lots = max(1, round(hedge / per_lot))
            rows.append(self._make_option_position(op_symbol, option, op_lots))
            rows.append(self._make_futures_position(
                fut_symbol, underlying, side * fut_lots, futures_type
            ))
            notes.append(
                f"{name} {option.strike_price:.0f} 買い×{op_lots} / "
                f"{futures_type} {'売' if side < 0 else '買'}×{fut_lots}"
            )

        if not rows:
            self._warn_preset(title, "\n".join(notes) or "追加できる建玉がありません")
            return

        self.sim_positions.extend(rows)
        self._refresh_sim_table()
        print(f"[{title}] " + " | ".join(notes))

    def _add_sim_option_only_set(
        self, title: str, op_symbol: str, plan: list
    ) -> None:
        """OPだけを固定枚数で積む。plan は (名前, 行使価格, 表から引く辞書, 枚数)。"""
        rows: list = []
        notes: list = []
        for name, strike, table, op_lots in plan:
            option = table.get(strike) if strike else None
            if option is None:
                notes.append(f"{name}: 行使価格が取れません")
                continue
            rows.append(self._make_option_position(op_symbol, option, op_lots))
            notes.append(f"{name} {option.strike_price:.0f} 買い×{op_lots}")

        if not rows:
            self._warn_preset(title, "\n".join(notes) or "追加できる建玉がありません")
            return

        # 同じセットの印。表ではこの印が続く行（先物なし）を1セットとして
        # 枠で囲み、合計損益をまとめて出す。
        if len(rows) > 1:
            set_id: str = f"{title}@{datetime.now().isoformat()}"
            for r in rows:
                r["set_id"] = set_id

        self.sim_positions.extend(rows)
        self._refresh_sim_table()
        print(f"[{title}] " + " | ".join(notes))

    @staticmethod
    def _option_futures_price(option: OptionData | None) -> float:
        """このOPの原資産（同じ限月の先物）の現在値。先物ミニの呼値に丸める。"""
        und = option.underlying if option else None
        if not und or not und.mid_price:
            return 0.0
        return PayoffDiagramChart._snap_price(und.mid_price, "futures", True)

    def _warn_preset(self, title: str, message: str) -> None:
        QtWidgets.QMessageBox.warning(self, title, message)

    def _rss_file_path(self) -> str:
        """Path to rss_fop.xlsx inside the vnpy_optionmaster package."""
        pkg_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(pkg_dir, "rss_fop.xlsx")

    def _check_rss_on_open(self) -> None:
        """On ペイオフ図 open: check that rss_fop.xlsx is open in the user's Excel.
        If it isn't open, create it (when it doesn't exist yet) or prompt the
        user to open it. The user must open it so the RSS add-in is loaded."""
        if getattr(self, "_rss_checked", False):
            return
        self._rss_checked = True

        try:
            from . import rss_import
        except Exception:
            return
        path: str = self._rss_file_path()

        try:
            _running, is_open = rss_import.workbook_status(path)
        except Exception as e:                       # pragma: no cover
            print(f"[RSS] status check failed: {e}")
            return

        if is_open:
            return                                    # already open — nothing to do

        if not os.path.exists(path):
            # Never created yet → auto-create with the formula.
            try:
                how = rss_import.create_rss_file(path)
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "RSSファイル作成失敗",
                    f"rss_fop.xlsx を作成できませんでした:\n{e}",
                    QtWidgets.QMessageBox.Ok,
                )
                return
            if how == "excel":
                QtWidgets.QMessageBox.information(
                    self, "RSSファイル作成",
                    "rss_fop.xlsx を作成し、Excelで開きました。\n"
                    "マーケットスピードII にログインすると建玉が取り込めます。\n\n"
                    f"{path}",
                    QtWidgets.QMessageBox.Ok,
                )
            else:
                QtWidgets.QMessageBox.information(
                    self, "RSSファイル作成",
                    "rss_fop.xlsx を作成しました。\n"
                    "マーケットスピードII とExcelを起動し、次のファイルを開いてください:\n\n"
                    f"{path}",
                    QtWidgets.QMessageBox.Ok,
                )
        else:
            # Exists but not open → ask the user to open it.
            QtWidgets.QMessageBox.information(
                self, "RSSファイル未オープン",
                "先物OP約定一覧を取り込むには rss_fop.xlsx を開いてください。\n"
                "マーケットスピードII とExcelを起動し、次のファイルを開いてください:\n\n"
                f"{path}",
                QtWidgets.QMessageBox.Ok,
            )

    def _find_chain_by_yymm(self, portfolio: "PortfolioData", yymm: str) -> str | None:
        """Find the chain_symbol (e.g. 'nk-2609.JPX') whose month == yymm."""
        for cs in portfolio.chains.keys():
            m = re.search(r"(\d{4})", cs)
            if m and m.group(1) == yymm:
                return cs
        return None

    @staticmethod
    def _snap_price(price: float, kind: str, is_mini: bool = True) -> float:
        """Snap a live mid price DOWN to the exchange tick grid (呼値).
          オプション: 価格>=300 は刻み5、<300 は刻み1
          先物:       日経225ミニ 刻み5 / 日経225先物(ラージ) 刻み10
        e.g. option 302.5→300, futures(mini) 67478→67475.
        """
        if not price or price <= 0:
            return price
        if kind == "futures":
            tick: float = 5.0 if is_mini else 10.0
        else:
            tick = 5.0 if price >= 300 else 1.0
        return math.floor(price / tick) * tick

    def _step_sigma(self) -> float:
        """Parse the ステップ combo ('0.5σ' / '1.0σ') → float σ increment."""
        txt = self.step_combo.currentText().replace("σ", "").strip()
        try:
            return float(txt)
        except ValueError:
            return 0.5

    def _on_scope_changed(self, *_args) -> None:
        """Re-run analysis when 価格範囲 / ステップ changes (auto-refresh)."""
        if self.mode_combo.currentIndex() == 1:
            if self.sim_positions:
                self.run_analysis()
        else:
            self.run_analysis()

    @staticmethod
    def _build_price_levels(
        ref_price: float, base: float | None, daily_iv: float | None,
        price_range: float, step_sigma: float,
    ) -> list[tuple[float, str]]:
        """Descending (price, label) rows for the result table.

        Price levels sit on a σ grid anchored at 前日終値 (base):
        price = base × (1 + dailyIV × σ), σ stepped by step_sigma, kept within
        [ref_price ± price_range]. Always includes 前日終値(±0) and 現在.
        Falls back to a fixed 500pt descending grid when base/dailyIV missing.
        """
        lo: float = ref_price - price_range
        hi: float = ref_price + price_range
        levels: list[tuple[float, str]] = []
        if base and daily_iv:
            lo_sig: float = (lo / base - 1.0) / daily_iv
            hi_sig: float = (hi / base - 1.0) / daily_iv
            k_lo: int = int(math.ceil(lo_sig / step_sigma))
            k_hi: int = int(math.floor(hi_sig / step_sigma))
            seen_zero: bool = False
            for k in range(k_lo, k_hi + 1):
                sig: float = k * step_sigma
                p: float = base * (1.0 + daily_iv * sig)
                if abs(sig) < 1e-9:
                    levels.append((p, "±0(前終)"))
                    seen_zero = True
                else:
                    levels.append((p, f"{sig:+.1f}σ"))
            if not seen_zero and lo <= base <= hi:
                levels.append((base, "±0(前終)"))
            if lo <= ref_price <= hi:
                levels.append((ref_price, "現在"))
            levels.sort(key=lambda t: t[0], reverse=True)
        else:
            p = hi
            while p >= lo - 1e-9:
                levels.append((float(p), ""))
                p -= 500.0
        return levels

    @staticmethod
    def _estimate_trade_fee_yen(pos: dict, price: float) -> float:
        """楽天証券の取引手数料(税込, 円) 見積り。未決済ポジションの決済手数料の
        概算に使う。https://www.rakuten-sec.co.jp/web/fop/futures/commission/
          日経225先物:   275円/枚
          日経225ミニ:   38円/枚 (38.5円 1円未満切捨)
          日経225オプション: 売買代金×0.198% 最低198円 (1円未満切捨, 1取引あたり)
        """
        lots: int = abs(int(round(pos.get("lots", 0))))
        if lots == 0:
            return 0.0
        if pos.get("kind") == "futures":
            fm: float = pos.get("futures_multiplier", 1.0)
            per: float = 38.0 if fm < 1.0 else 275.0     # ミニ / ラージ
            return per * lots
        # 日経225オプション: 売買代金(円) = 単価(pt) × 枚数 × 1000
        notional: float = price * lots * 1000.0
        return max(198.0, float(math.floor(notional * 0.00198)))

    @staticmethod
    def _find_option_by_strike(chain: "ChainData", cp: str, strike: int) -> "OptionData | None":
        options_dict = chain.calls if cp == "C" else chain.puts
        for option in options_dict.values():
            if int(round(option.strike_price)) == int(strike):
                return option
        return None

    def _import_rss_executions(self) -> None:
        """Import 先物OP約定一覧 from マーケットスピードII RSS and rebuild positions.

        All fills (opens + closes) are read and matched per contract by FIFO
        (先入先出): 買建/売建 open lots; 転売 closes longs, 買戻 closes shorts,
        oldest lot first. Each closed match becomes a 決済み row (→ 実現損益);
        remaining open lots become open rows (→ 合計損益). 手数料+税金 of both
        the open and the close go into the 手数料 column. Previously RSS-imported
        rows are replaced each click; manually-added rows are kept.

        1回の取込で新しく入った約定の建玉は1グループ（rss_batch）になり、表では
        枠で囲んで 合計損益 をまとめて出す。番号は約定の履歴に残すので、次の
        取込で行を作り直しても、前のグループとは混ざらない。
        """
        try:
            from .rss_import import read_fop_executions, parse_instrument
        except Exception as e:                       # pragma: no cover
            QtWidgets.QMessageBox.warning(
                self, "RSS取込エラー", f"RSSモジュールの読み込みに失敗しました:\n{e}",
                QtWidgets.QMessageBox.Ok,
            )
            return

        try:
            executions = read_fop_executions()
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "RSS取込エラー", str(e), QtWidgets.QMessageBox.Ok,
            )
            return

        if not executions:
            QtWidgets.QMessageBox.information(
                self, "RSS取込",
                "先物OP約定一覧にデータが見つかりませんでした。\n"
                "（マーケットスピードIIにログイン済みで、当日約定があるか確認してください）",
                QtWidgets.QMessageBox.Ok,
            )
            return

        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        # --- Merge current fills into the persistent ledger ----------------
        # RSS 約定一覧 is current-day only, so accumulate every unique fill seen
        # across days/clicks and never remove prior-day fills. Dedup re-reads by
        # a signature whose date is NORMALISED (parsed → ISO) so a re-read with a
        # different date-string format does not look like a new fill.
        def _exec_dt(d: dict) -> datetime:
            s = str(d.get("date", "")).strip()
            for fmt in ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d",
                        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                try:
                    return datetime.strptime(s, fmt)
                except ValueError:
                    continue
            return datetime.min

        def _sig(d: dict) -> str:
            dt = _exec_dt(d)
            dkey = dt.isoformat() if dt != datetime.min else str(d.get("date", "")).strip()
            return (f"{dkey}|{d['code']}|{d['trade']}|"
                    f"{d['qty']:.4f}|{d['price']:.4f}|{d['fee']:.2f}|{d['tax']:.2f}")

        ledger_counts = Counter(_sig(e) for e in self._rss_ledger)
        added_new: int = 0
        # 今回の取込で新しく入る約定に付けるグループ番号
        new_batch: int = max((e.get("batch", 0) for e in self._rss_ledger), default=0) + 1
        for ex in executions:
            d = {"date": ex.date, "code": ex.code, "name": ex.name,
                 "trade": ex.trade, "qty": ex.qty, "price": ex.price,
                 "fee": ex.fee, "tax": ex.tax, "batch": new_batch}
            sig = _sig(d)
            if ledger_counts.get(sig, 0) > 0:
                ledger_counts[sig] -= 1               # already in the ledger
            else:
                self._rss_ledger.append(d)            # new fill → keep forever
                added_new += 1

        # Sort the whole ledger chronologically for FIFO matching.
        indexed = list(enumerate(self._rss_ledger))
        indexed.sort(key=lambda p: (_exec_dt(p[1]), p[0]))

        # Group parsed fills by contract (kind/month/CP/strike/mini).
        groups: dict[tuple, list] = {}
        unparsed: list[str] = []
        for _, d in indexed:
            info = parse_instrument(d["name"], d["code"])
            if info is None:
                unparsed.append(d["name"])
                continue
            ckey = (info["kind"], info["yymm"], info["cp"], info["strike"], info["is_mini"])
            groups.setdefault(ckey, []).append((d, info))

        # FIFO match per contract → position specs (open + closed lots).
        specs: list[dict] = []
        leftover: list[str] = []

        def _fifo_close(queue, q: float, price: float, fpu: float,
                        side_sign: int, info0: dict) -> float:
            """Close q units FIFO from queue, appending 決済み specs; return leftover."""
            while q > 0 and queue:
                lot = queue[0]                        # [qty, price, fee_per_unit, entry_dt, batch]
                m = min(lot[0], q)
                specs.append({
                    "info": info0, "lots": side_sign * m,
                    "entry_price": lot[1], "closed": True,
                    "close_price": price, "fee": m * lot[2] + m * fpu,
                    "entry_dt": lot[3], "batch": lot[4],
                })
                lot[0] -= m
                q -= m
                if lot[0] <= 0:
                    queue.popleft()
            return q

        for ckey, items in groups.items():
            info0 = items[0][1]
            longs: deque = deque()                    # [qty, price, fee_per_unit, entry_dt, batch]
            shorts: deque = deque()
            for d, _info in items:
                qty = d["qty"]
                price = d["price"]
                fpu = (d["fee"] + d["tax"]) / qty if qty else 0.0
                dt = _exec_dt(d)
                batch: int = d.get("batch", 0)
                trade = d["trade"]
                if trade == "買建":
                    longs.append([qty, price, fpu, dt, batch])
                elif trade == "売建":
                    shorts.append([qty, price, fpu, dt, batch])
                elif trade == "転売":                  # close long
                    rem = _fifo_close(longs, qty, price, fpu, +1, info0)
                    if rem > 0:
                        leftover.append(f"{info0['raw']} 転売{rem:g}(対応建玉なし)")
                elif trade == "買戻":                  # close short
                    rem = _fifo_close(shorts, qty, price, fpu, -1, info0)
                    if rem > 0:
                        leftover.append(f"{info0['raw']} 買戻{rem:g}(対応建玉なし)")
                # else (SQ決済 等) は無視
            for lot in longs:
                if lot[0] > 0:
                    specs.append({"info": info0, "lots": lot[0], "entry_price": lot[1],
                                  "closed": False, "close_price": 0.0, "fee": lot[0] * lot[2],
                                  "entry_dt": lot[3], "batch": lot[4]})
            for lot in shorts:
                if lot[0] > 0:
                    specs.append({"info": info0, "lots": -lot[0], "entry_price": lot[1],
                                  "closed": False, "close_price": 0.0, "fee": lot[0] * lot[2],
                                  "entry_dt": lot[3], "batch": lot[4]})

        # Order specs by the OPEN fill's timestamp so each option and its hedge
        # future (entered back-to-back) stay adjacent → the 合計損益 per-set
        # column pairs option ↔ future correctly. Stable within equal times.
        # 取込グループを先に並べ、同じグループの行が必ず続くようにする。決済
        # された行も、建てたときのグループに残る。
        specs.sort(key=lambda sp: (sp["batch"], sp["entry_dt"]))

        # 取込のたびにRSS行は作り直すので、前回の取込で記録した「建てた時点」の
        # 値（建時刻・建IV・建てた時点の先物・建Δ等）は、同じ約定（銘柄・建値・
        # 約定日時）の行から引き継ぐ。引き継がないと、転売・買戻で一部が決済され
        # 行が分かれたり作り直されたりするたびに、残っている建玉の建時刻・建IV・
        # 先物差 が取込時点の値に戻ってしまう。初めて見る約定だけ今の値で建てる。
        carry_fields: tuple = (
            "entry_time", "entry_iv", "entry_futures_price", "entry_underlying",
            "entry_tte", "entry_delta", "entry_gamma", "entry_theta", "entry_vega",
        )
        prev_entries: dict = {}
        for p in self.sim_positions:
            if p.get("rss_imported") and p.get("entry_time"):
                key = (p.get("vt_symbol", ""), p.get("entry_price"), p.get("rss_entry_dt", ""))
                prev_entries.setdefault(
                    key, {f: p[f] for f in carry_fields if f in p}
                )

        def _rss_entry_dt_str(spec: dict) -> str:
            entry_dt = spec.get("entry_dt")
            return (
                entry_dt.isoformat()
                if isinstance(entry_dt, datetime) and entry_dt != datetime.min else ""
            )

        # Replace RSS-imported rows, keep manual ones.
        self.sim_positions = [p for p in self.sim_positions if not p.get("rss_imported")]

        added: int = 0
        closed_n: int = 0
        skipped: list[str] = []
        for spec in specs:
            info = spec["info"]
            lots = int(round(spec["lots"]))
            if lots == 0:
                continue
            chain_symbol = self._find_chain_by_yymm(portfolio, info["yymm"])
            if not chain_symbol:
                skipped.append(f"{info['raw']} (限月{info['yymm']}のチェーンなし)")
                continue
            chain: ChainData | None = portfolio.chains.get(chain_symbol)
            if not chain:
                skipped.append(f"{info['raw']} (チェーン取得失敗)")
                continue

            is_closed: bool = spec["closed"]
            if info["kind"] == "option":
                option = self._find_option_by_strike(chain, info["cp"], info["strike"])
                if option is None:
                    skipped.append(f"{info['raw']} (行使価格{info['strike']}未検出)")
                    continue
                entry_underlying = option.underlying.mid_price if option.underlying else 0
                rss_entry_dt: str = _rss_entry_dt_str(spec)
                prev: dict = prev_entries.get(
                    (option.vt_symbol, spec["entry_price"], rss_entry_dt), {}
                )
                row: dict = {
                    "entry_futures_price": self._option_futures_price(option),
                    "rss_entry_dt": rss_entry_dt,
                    "option_data": option,
                    "underlying_data": None,
                    "chain_symbol": chain_symbol,
                    "kind": "option",
                    "cp": option.option_type,
                    "strike": option.strike_price,
                    "lots": lots,
                    "entry_price": spec["entry_price"],
                    "entry_iv": option.mid_impv,
                    "entry_underlying": entry_underlying,
                    "entry_tte": option.time_to_expiry,
                    "entry_time": datetime.now().isoformat(),
                    "entry_delta": option.theo_delta,
                    "entry_gamma": option.theo_gamma,
                    "entry_theta": option.theo_theta,
                    "entry_vega": option.theo_vega,
                    "size": option.size,
                    "label": f"{info['cp']}{option.strike_price:.0f}",
                    "vt_symbol": option.vt_symbol,
                    "enabled": True,
                    "closed": is_closed,
                    "close_price": spec["close_price"],
                    "fee": spec["fee"],
                    "rss_imported": True,
                    "rss_batch": spec["batch"],
                }
                # 前回の取込にあった約定なら、建てた時点の値をそのまま使う
                # （0 や空で記録されていたものは今の値で埋める）。
                row.update({f: v for f, v in prev.items() if v})
                self.sim_positions.append(row)
            else:  # futures
                underlying = chain.underlying
                if underlying is None:
                    skipped.append(f"{info['raw']} (先物原資産なし)")
                    continue
                futures_multiplier = 0.1 if info["is_mini"] else 1.0
                futures_type = "先物ミニ" if info["is_mini"] else "先物ラージ"
                rss_entry_dt = _rss_entry_dt_str(spec)
                prev = prev_entries.get(
                    (underlying.vt_symbol, spec["entry_price"], rss_entry_dt), {}
                )
                self.sim_positions.append({
                    "rss_entry_dt": rss_entry_dt,
                    "option_data": None,
                    "underlying_data": underlying,
                    "chain_symbol": chain_symbol,
                    "kind": "futures",
                    "cp": 0,
                    "strike": 0,
                    "lots": lots,
                    "entry_price": spec["entry_price"],
                    "entry_iv": 0,
                    "entry_underlying": spec["entry_price"],
                    "entry_tte": 0,
                    # 先物は建時刻だけ引き継ぐ（他は建値から決まる）
                    "entry_time": prev.get("entry_time") or datetime.now().isoformat(),
                    "entry_delta": underlying.size * futures_multiplier,
                    "entry_gamma": 0,
                    "entry_theta": 0,
                    "entry_vega": 0,
                    "size": underlying.size,
                    "futures_multiplier": futures_multiplier,
                    "label": f"{futures_type} {chain_symbol.split('.')[0]}",
                    "vt_symbol": underlying.vt_symbol,
                    "enabled": True,
                    "closed": is_closed,
                    "close_price": spec["close_price"],
                    "fee": spec["fee"],
                    "rss_imported": True,
                    "rss_batch": spec["batch"],
                })
            added += 1
            if is_closed:
                closed_n += 1

        self._refresh_sim_table()
        self._save_settings()

        # Summary
        new_rows: int = sum(
            1 for p in self.sim_positions
            if p.get("rss_imported") and p.get("rss_batch", 0) == new_batch
        )
        msg = (f"RSS約定を再構成: {added}件（うち決済み {closed_n}件）。\n"
               + (f"新しい建玉 {new_rows}件を取込グループ{new_batch}にまとめました。\n"
                  if new_rows else "") +
               f"今回読込 {len(executions)}件（新規 {added_new}件）/ 累計 {len(self._rss_ledger)}件を保持中。")
        if leftover:
            msg += "\n\n[対応建玉なしの決済 " + str(len(leftover)) + "件]\n" + "\n".join(leftover[:10])
        if skipped:
            msg += "\n\n[未マッチ " + str(len(skipped)) + "件]\n" + "\n".join(skipped[:10])
        if unparsed:
            msg += "\n\n[銘柄名称の解析不可 " + str(len(unparsed)) + "件]\n" + "\n".join(unparsed[:10])
        QtWidgets.QMessageBox.information(self, "RSS取込", msg, QtWidgets.QMessageBox.Ok)

    def _clear_rss_history(self) -> None:
        """Clear the RSS execution ledger and remove all RSS-imported rows."""
        n_ledger: int = len(self._rss_ledger)
        n_rows: int = sum(1 for p in self.sim_positions if p.get("rss_imported"))
        if n_ledger == 0 and n_rows == 0:
            QtWidgets.QMessageBox.information(
                self, "RSS履歴クリア", "クリアする履歴はありません。",
                QtWidgets.QMessageBox.Ok,
            )
            return
        reply = QtWidgets.QMessageBox.question(
            self, "RSS履歴クリア",
            f"RSS約定履歴 {n_ledger}件 と RSS取込行 {n_rows}件 を削除します。\n"
            "よろしいですか？（手動追加した行は残ります）",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        self._rss_ledger = []
        self.sim_positions = [p for p in self.sim_positions if not p.get("rss_imported")]
        self._refresh_sim_table()
        self._save_settings()

    def _remove_sim_row(self) -> None:
        row: int = self.sim_table.currentRow()
        if 0 <= row < len(self.sim_positions):
            self.sim_positions.pop(row)
            self._refresh_sim_table()

    def _refresh_sim_table(self) -> None:
        """Rebuild the sim table display from self.sim_positions."""
        # 銘柄が作り直されていたら、古い実体のまま表示しないよう繋ぎ直す。
        self._resync_sim_instruments()
        # Identify the cell currently being edited (if any) so the live-price
        # refresh doesn't clobber the user's in-progress input.
        editing_row: int = -1
        editing_col: int = -1
        if self.sim_table.state() == QtWidgets.QAbstractItemView.State.EditingState:
            idx = self.sim_table.currentIndex()
            if idx.isValid():
                editing_row = idx.row()
                editing_col = idx.column()

        # Block itemChanged signals during rebuild
        self.sim_table.blockSignals(True)
        self.sim_table.setRowCount(len(self.sim_positions))
        total_pnl: float = 0.0
        realized_pnl: float = 0.0
        # Per-row P&L and option/futures flag, for the per-set 合計損益 column.
        row_pnls: list[float] = []
        row_is_option: list[bool] = []
        # Per-row futures diff (current − entry price); None for option rows.
        row_fut_diffs: list[float | None] = []
        # Option rows: current futures − futures price recorded at entry. Used for
        # 先物差 only when the option's set has no futures row.
        row_opt_fut_diffs: list[float | None] = []

        for row, pos in enumerate(self.sim_positions):
            month_display: str = pos["chain_symbol"].split(".")[0]
            opt: OptionData | None = pos["option_data"]
            und: UnderlyingData | None = pos["underlying_data"]
            entry_price: float = pos.get("entry_price", 0)
            entry_iv: float = pos.get("entry_iv", 0)
            entry_underlying: float = pos.get("entry_underlying", 0)
            entry_tte: float = pos.get("entry_tte", 0)
            entry_delta: float = pos.get("entry_delta", 0)
            entry_gamma: float = pos.get("entry_gamma", 0)
            entry_theta: float = pos.get("entry_theta", 0)
            entry_vega: float = pos.get("entry_vega", 0)
            lots: int = pos["lots"]
            size: int = pos["size"]
            enabled: bool = pos.get("enabled", True)
            closed: bool = pos.get("closed", False)
            close_price: float = pos.get("close_price", 0.0)
            fee: float = pos.get("fee", 0.0)          # 手数料 + 税金 (cost)

            # Current greeks
            cur_delta: float = 0
            cur_gamma: float = 0
            cur_theta: float = 0
            cur_vega: float = 0
            cur_underlying: float = 0
            cur_tte: float = 0
            cur_iv_dec: float = 0

            if pos["kind"] == "futures":
                fm: float = pos.get("futures_multiplier", 1.0)
                type_str = pos.get("label", "先物").split(" ")[0]
                strike_str = "-"
                # Fall back to the hand-input 現在値 when no live price (e.g.
                # out of NK225_OP_STRIKE_SCOPE → no updates).
                cur_price: float = (
                    self._snap_price(und.mid_price, "futures", fm < 1.0)
                    if und and und.mid_price
                    else pos.get("manual_price", 0.0)
                )
                current_price_str = f"{cur_price:.0f}" if cur_price else ""
                entry_iv_str = "-"
                current_iv = "-"
                pnl: float = (cur_price - entry_price) * lots * size * fm if cur_price else 0
                cur_delta = und.size * fm if und else 0
                cur_underlying = cur_price
            else:
                fm = 1.0
                type_str = "コール" if pos["cp"] > 0 else "プット"
                strike_str = f"{pos['strike']:.0f}"
                # Fall back to the hand-input 現在値 when no live price (e.g.
                # out of NK225_OP_STRIKE_SCOPE → no updates).
                cur_price = (
                    self._snap_price(opt.mid_price, "option")
                    if opt and opt.mid_price
                    else pos.get("manual_price", 0.0)
                )
                current_price_str = f"{cur_price:.1f}" if cur_price else ""
                entry_iv_str = f"{entry_iv * 100:.2f}" if entry_iv else "-"
                current_iv = f"{opt.mid_impv * 100:.2f}" if opt and opt.mid_impv else ""
                pnl = (cur_price - entry_price) * lots * size if cur_price else 0
                if opt:
                    cur_delta = opt.theo_delta
                    cur_gamma = opt.theo_gamma
                    cur_theta = opt.theo_theta
                    cur_vega = opt.theo_vega
                    cur_underlying = opt.underlying.mid_price if opt.underlying else 0
                    cur_tte = opt.time_to_expiry
                    cur_iv_dec = opt.mid_impv or 0

            # Override PnL for closed positions: realized (close_price - entry_price)
            if closed:
                pnl = (close_price - entry_price) * lots * size * fm

            # Estimated Rakuten trading fee (税込) for closing an OPEN position.
            # Closed rows already have their actual close fee inside `fee`.
            trade_fee: float = 0.0
            if not closed:
                est_price: float = cur_price if cur_price else entry_price
                trade_fee = self._estimate_trade_fee_yen(pos, est_price)

            # Subtract commission + tax (手数料+税金) and the estimated close fee
            # from the P&L. Fees are in yen while P&L is in 千円, so scale /1000.
            pnl -= fee / 1000.0
            pnl -= trade_fee / 1000.0

            if enabled:
                if closed:
                    realized_pnl += pnl
                else:
                    total_pnl += pnl

            # Contributions (Taylor decomposition of PnL: entry → current)
            ds: float = cur_underlying - entry_underlying if cur_underlying and entry_underlying else 0
            # Elapsed days from entry_time (wall clock) for theta decay
            dt_days: float = 0
            entry_time_str: str = pos.get("entry_time", "")
            if entry_time_str:
                try:
                    entry_dt = datetime.fromisoformat(entry_time_str)
                    dt_days = (datetime.now() - entry_dt).total_seconds() / 86400.0
                except ValueError:
                    pass
            dv_pct: float = (cur_iv_dec - entry_iv) * 100 if pos["kind"] != "futures" else 0
            delta_contrib: float = entry_delta * ds * lots
            gamma_contrib: float = 0.5 * entry_gamma * ds * ds * lots
            theta_contrib: float = entry_theta * dt_days * lots
            vega_contrib: float = entry_vega * dv_pct * lots

            has_pnl: bool = bool(cur_price or closed or fee or trade_fee)
            pnl_str: str = f"{pnl:.1f}" if has_pnl else ""

            # Track for the per-set columns (filled after the loop).
            row_pnls.append(pnl if has_pnl else 0.0)
            is_futures_row: bool = pos["kind"] == "futures"
            row_is_option.append(not is_futures_row)
            if is_futures_row and cur_price:
                row_fut_diffs.append(cur_price - entry_price)
            else:
                row_fut_diffs.append(None)
            opt_fut_diff: float | None = None
            if not is_futures_row and opt is not None and not closed:
                entry_fut: float = pos.get("entry_futures_price", 0.0) or 0.0
                cur_fut: float = self._option_futures_price(opt)
                if entry_fut and cur_fut:
                    opt_fut_diff = cur_fut - entry_fut
            row_opt_fut_diffs.append(opt_fut_diff)

            # Column 0: checkbox for enabled state
            check_item = QtWidgets.QTableWidgetItem()
            check_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsUserCheckable
                | QtCore.Qt.ItemFlag.ItemIsEnabled
            )
            check_item.setCheckState(
                QtCore.Qt.CheckState.Checked if enabled
                else QtCore.Qt.CheckState.Unchecked
            )
            self.sim_table.setItem(row, 0, check_item)

            def fmt(v: float, prec: int = 2) -> str:
                return f"{v:.{prec}f}" if v else "-"

            # IV差分 (%)
            iv_diff: float = dv_pct if pos["kind"] != "futures" else 0
            iv_diff_str: str = f"{iv_diff:+.2f}" if pos["kind"] != "futures" and cur_iv_dec else "-"

            # Entry time display (MM/DD HH:MM)
            entry_time_display: str = ""
            if entry_time_str:
                try:
                    entry_dt_disp = datetime.fromisoformat(entry_time_str)
                    entry_time_display = entry_dt_disp.strftime("%m/%d %H:%M")
                except ValueError:
                    pass

            values: list[str] = [
                month_display, type_str, strike_str,
                str(lots),
                entry_time_display,
                f"{entry_price:.1f}" if entry_price else "",
                current_price_str,
                entry_iv_str,
                current_iv,
                iv_diff_str,
                "",         # 先物差 (per-set) — filled after the loop
                "",         # 合計損益 (per-set) — filled after the loop
                pnl_str,
                # Contributions (moved after 損益)
                f"{delta_contrib:.1f}",
                f"{gamma_contrib:.1f}",
                f"{theta_contrib:.1f}",
                f"{vega_contrib:.1f}",
                # Entry greeks (per-position: multiplied by lots)
                fmt(entry_delta * lots, 2),
                fmt(entry_gamma * lots, 6),
                fmt(entry_theta * lots, 2),
                fmt(entry_vega * lots, 2),
                # Current greeks (per-position: multiplied by lots)
                fmt(cur_delta * lots, 2),
                fmt(cur_gamma * lots, 6),
                fmt(cur_theta * lots, 2),
                fmt(cur_vega * lots, 2),
            ]
            # Columns with red/green coloring (plus=red, minus=green)
            # Indices after inserting 先物差(11) & 合計損益(12): 損益=13, 寄与=14-17
            pnl_col: int = 13
            contrib_cols: set[int] = {14, 15, 16, 17}
            for i, val in enumerate(values):
                col = i + 1
                if row == editing_row and col == editing_col:
                    continue  # leave the in-edit cell alone
                item = QtWidgets.QTableWidgetItem(val)
                if col in (4, 6, 7):  # 枚数 / 建値 / 現在値(手入力) columns are editable
                    item.setFlags(
                        QtCore.Qt.ItemFlag.ItemIsEnabled
                        | QtCore.Qt.ItemFlag.ItemIsSelectable
                        | QtCore.Qt.ItemFlag.ItemIsEditable
                    )
                else:
                    item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
                if (col == pnl_col or col in contrib_cols) and val and val != "-":
                    try:
                        num = float(val)
                        if num > 0:
                            item.setForeground(QtGui.QColor(255, 100, 100))
                        elif num < 0:
                            item.setForeground(QtGui.QColor(100, 255, 100))
                    except ValueError:
                        pass
                self.sim_table.setItem(row, col, item)

            # Column 26: 決済済 checkbox
            closed_item = QtWidgets.QTableWidgetItem()
            closed_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsUserCheckable
                | QtCore.Qt.ItemFlag.ItemIsEnabled
            )
            closed_item.setCheckState(
                QtCore.Qt.CheckState.Checked if closed
                else QtCore.Qt.CheckState.Unchecked
            )
            self.sim_table.setItem(row, 26, closed_item)

            # Column 27: 決済値 editable
            close_val_str: str = f"{close_price:.1f}" if close_price else ""
            close_val_item = QtWidgets.QTableWidgetItem(close_val_str)
            close_val_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled
                | QtCore.Qt.ItemFlag.ItemIsSelectable
                | QtCore.Qt.ItemFlag.ItemIsEditable
            )
            self.sim_table.setItem(row, 27, close_val_item)

            # Column 28: 手数料 (手数料+税金) in 千円 — read-only cost, already
            # subtracted from the 損益 / 合計損益 columns.
            fee_item = QtWidgets.QTableWidgetItem(f"{fee / 1000.0:.3f}" if fee else "")
            fee_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
            )
            self.sim_table.setItem(row, 28, fee_item)

            # Column 29: 取引手数料(税込) — estimated close fee (千円) for OPEN
            # positions, already subtracted from 損益 / 合計損益.
            tfee_item = QtWidgets.QTableWidgetItem(
                f"{trade_fee / 1000.0:.3f}" if trade_fee else ""
            )
            tfee_item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
            )
            self.sim_table.setItem(row, 29, tfee_item)

        # Per-set columns: a set = 1 option row + the 1 following futures row;
        # consecutive option rows added together by a セット button (same
        # set_id, no futures row) are one set; a lone option (next row is
        # another option) is its own set; an orphan futures row is its own set.
        # RSS rows added by the same 約定取込 click (same rss_batch) are one set
        # however many rows it has; 先物差 is still shown per option+futures pair.
        # Values are shown on the set's leading row.
        #   先物差 (col 11)  = futures leg's (current − entry) in the set
        #   合計損益 (col 12) = sum of the set's rows' P&L
        def _colored_item(text: str, value: float) -> QtWidgets.QTableWidgetItem:
            it = QtWidgets.QTableWidgetItem(text)
            it.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
            )
            if value > 0:
                it.setForeground(QtGui.QColor(255, 100, 100))
            elif value < 0:
                it.setForeground(QtGui.QColor(100, 255, 100))
            return it

        n_rows: int = len(self.sim_positions)
        row_bounds: dict = {}
        # 取込グループの番号。手で足した行と、番号を付ける前の取込の行は 0
        batches: list[int] = [
            p.get("rss_batch", 0) if p.get("rss_imported") else 0
            for p in self.sim_positions
        ]

        def _pair_end(k: int, end: int) -> int:
            """k 行目から始まる組（OP＋すぐ下の先物、または1行だけ）の次の行。"""
            paired: bool = (
                row_is_option[k] and k + 1 < end and not row_is_option[k + 1]
                and batches[k + 1] == batches[k]
            )
            return k + 2 if paired else k + 1

        i: int = 0
        while i < n_rows:
            # セットボタンで積んだOPだけの組（set_id が同じで先物の行が無い）:
            # 続いている行をまとめて1セットにする。
            set_id: str = self.sim_positions[i].get("set_id", "")
            j: int = i
            while (
                set_id and j < n_rows and row_is_option[j]
                and self.sim_positions[j].get("set_id", "") == set_id
            ):
                j += 1
            batch: int = batches[i]
            if batch:
                # 同じ取込で入った行は、何行でもまとめて1セットにする。
                j = i
                while j < n_rows and batches[j] == batch:
                    j += 1
            elif j - i <= 1:
                j = _pair_end(i, n_rows)
            set_rows: list[int] = list(range(i, j))
            i = j
            leader: int = set_rows[0]

            # 2行以上がひとまとまりのときだけ枠で囲む。単独の行に枠を
            # 描くと、どれがセットなのか分からなくなる。
            if len(set_rows) > 1:
                for position, r in enumerate(set_rows):
                    row_bounds[r] = (position == 0, position == len(set_rows) - 1)

            # 先物差: futures diff within the set (blank if no futures row)
            # 取込グループには建値の違う先物が何本も入りうるので、足さずに
            # 中の組（OP＋先物）ごとに出す。
            fut_sets: list[list[int]] = [set_rows]
            if batch:
                fut_sets = []
                k: int = leader
                while k < j:
                    k_end: int = _pair_end(k, j)
                    fut_sets.append(list(range(k, k_end)))
                    k = k_end
            for fut_rows in fut_sets:
                first: int = fut_rows[0]
                fut_vals: list[float] = [
                    row_fut_diffs[r] for r in fut_rows if row_fut_diffs[r] is not None
                ]
                if not fut_vals and row_opt_fut_diffs[first] is not None:
                    # 先物の付いていないOP単独の行: そのOPの先物の値動きで代用する。
                    fut_vals = [row_opt_fut_diffs[first]]
                if fut_vals:
                    fut_total: float = sum(fut_vals)
                    self.sim_table.setItem(
                        first, 11, _colored_item(f"{fut_total:+.0f}", fut_total)
                    )

            # 合計損益: sum of the set's P&L
            set_total: float = sum(row_pnls[r] for r in set_rows)
            total_item = _colored_item(f"{set_total:.1f}", set_total)
            if batch:
                total_item.setToolTip(f"取込グループ{batch}（{len(set_rows)}行）の合計損益")
            self.sim_table.setItem(leader, 12, total_item)

        self.sim_table.blockSignals(False)

        self.sim_set_delegate.row_bounds = row_bounds
        self.sim_table.viewport().update()

        # Update total P&L label (unrealized)
        if total_pnl > 0:
            color = "color: #ff6464;"
        elif total_pnl < 0:
            color = "color: #64ff64;"
        else:
            color = ""
        self.sim_total_pnl_label.setText(f"合計損益: {total_pnl:.3f}")
        self.sim_total_pnl_label.setStyleSheet(f"font-weight: bold; font-size: 13px; {color}")

        # Update realized P&L label (実現損益)
        if realized_pnl > 0:
            r_color = "color: #ff6464;"
        elif realized_pnl < 0:
            r_color = "color: #64ff64;"
        else:
            r_color = ""
        self.sim_realized_pnl_label.setText(f"実現損益: {realized_pnl:.3f}")
        self.sim_realized_pnl_label.setStyleSheet(f"font-weight: bold; font-size: 13px; {r_color}")

        # Auto-size columns to content for a compact layout
        self.sim_table.resizeColumnsToContents()

    def _on_sim_table_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Handle checkbox toggle and 枚数 edit in the sim table."""
        col: int = item.column()
        row: int = item.row()
        if not (0 <= row < len(self.sim_positions)):
            return

        if col == 0:
            new_enabled: bool = item.checkState() == QtCore.Qt.CheckState.Checked
            if self.sim_positions[row].get("enabled", True) == new_enabled:
                return
            self.sim_positions[row]["enabled"] = new_enabled
            self._refresh_sim_table()
            self._run_sim_analysis()
        elif col == 4:  # 枚数 column
            try:
                new_lots: int = int(item.text())
            except ValueError:
                self._refresh_sim_table()
                return
            if self.sim_positions[row].get("lots", 0) == new_lots:
                return
            self.sim_positions[row]["lots"] = new_lots
            self._refresh_sim_table()
            self._run_sim_analysis()
        elif col == 6:  # 建値 column
            text: str = item.text().strip()
            try:
                new_entry_price: float = float(text) if text else 0.0
            except ValueError:
                self._refresh_sim_table()
                return
            if self.sim_positions[row].get("entry_price", 0.0) == new_entry_price:
                return
            self.sim_positions[row]["entry_price"] = new_entry_price
            self._refresh_sim_table()
            self._run_sim_analysis()
        elif col == 7:  # 現在値 (手入力) — used when no live price is available
            text: str = item.text().strip()
            try:
                new_manual_price: float = float(text) if text else 0.0
            except ValueError:
                self._refresh_sim_table()
                return
            if self.sim_positions[row].get("manual_price", 0.0) == new_manual_price:
                return
            self.sim_positions[row]["manual_price"] = new_manual_price
            self._refresh_sim_table()
            self._run_sim_analysis()
        elif col == 26:  # 決済済 checkbox
            new_closed: bool = item.checkState() == QtCore.Qt.CheckState.Checked
            pos_row = self.sim_positions[row]
            if pos_row.get("closed", False) == new_closed:
                return
            pos_row["closed"] = new_closed
            # Auto-fill 決済値 with current mid-price on close toggle (if still blank)
            if new_closed and not pos_row.get("close_price", 0.0):
                opt = pos_row.get("option_data")
                und = pos_row.get("underlying_data")
                live_price: float = 0.0
                if pos_row.get("kind") == "futures":
                    live_price = und.mid_price if und and und.mid_price else 0.0
                else:
                    live_price = opt.mid_price if opt and opt.mid_price else 0.0
                if live_price:
                    pos_row["close_price"] = live_price
            self._refresh_sim_table()
            self._run_sim_analysis()
        elif col == 27:  # 決済値 editable
            text: str = item.text().strip()
            try:
                new_close_price: float = float(text) if text else 0.0
            except ValueError:
                self._refresh_sim_table()
                return
            if self.sim_positions[row].get("close_price", 0.0) == new_close_price:
                return
            self.sim_positions[row]["close_price"] = new_close_price
            self._refresh_sim_table()
            self._run_sim_analysis()

    def _on_update_timer(self) -> None:
        """Periodic refresh for real-time updates in simulation mode."""
        if self.mode_combo.currentIndex() != 1:
            return
        if not self.sim_positions:
            return
        # _refresh_sim_table skips the specific cell that's currently being
        # edited, so live-price updates flow through the rest of the table.
        self._refresh_sim_table()
        self._run_sim_analysis()
        if self._iv_hist_tab_shown():
            self._update_iv_history_chart()

    # ------------------------------------------------------------------
    #  IV推移 tab: 選んだオプション行の、建時刻からのIV（建IV比）
    # ------------------------------------------------------------------
    # DBの15分足を読み直す間隔（秒）。その間はライブIVだけで最後の点を動かす。
    IV_HIST_DB_INTERVAL: float = 30.0
    # 既定値の版。既定値を変えて、保存済みの設定にも一度だけ効かせたいとき上げる。
    IV_HIST_DEFAULTS_VER: int = 4
    # マウスが止まってから、カーソルの縦線とその時刻の値を残しておく時間（ミリ秒）
    IV_HIST_CURSOR_HOLD_MS: int = 10_000
    # 何本選んでも見分けられるよう、コールは赤系・プットは青系で順に色を変える
    # 日経VI の線はエントリー判定と同じマゼンタ（コールの色には使わない）
    IV_HIST_VI_COLOR: str = "#ff40ff"
    # 1限月だけのVI。日経VI の仲間と分かるよう、同じ色の薄いもの
    IV_HIST_VI_M1_COLOR: str = "#ffb0ff"
    IV_HIST_VI_M1_LABEL: str = "VI 1限月"
    # 先物の移動分を除いた VI 1限月。VI 1限月 と見比べるので、はっきり違う黄緑
    IV_HIST_VI_M1_FIX_COLOR: str = "#a0ff40"
    IV_HIST_VI_M1_FIX_LABEL: str = "VI 1限月（行使価格固定）"
    # 先物の移動分を除いた日経VI。マゼンタの2本と同じく、日経VI のほうを濃くする
    IV_HIST_VI_FIX_COLOR: str = "#20c020"
    IV_HIST_VI_FIX_LABEL: str = "日経VI（行使価格固定）"
    IV_HIST_CALL_COLORS: tuple = ("#ff4040", "#ffa500", "#ff9090", "#ffff00")
    IV_HIST_PUT_COLORS: tuple = ("#4bffff", "#9b7bff", "#00ff80", "#6f9bff")

    @staticmethod
    def _iv_hist_vi_fix_tip(m1: bool) -> str:
        """「VI1限月固定」「日経VI固定」の説明。表を出すのでHTML
        （white-space:nowrap で勝手な折り返しを防ぐ）。"""
        name: str = "VI 1限月" if m1 else "日経VI"
        color: str = "黄緑" if m1 else "緑"
        months: str = "1限月" if m1 else "1限月と2限月"
        rows: list[tuple[str, str, str]] = [
            ("下がる", "横ばい", "先物が上がっただけ。IVは売られていない"),
            ("下がる", "下がる", "IVが本当に下がっている"),
            ("上がる", "横ばい", "先物が下がっただけ。IVは買われていない"),
            ("上がる", "上がる", "IVが本当に上がっている（警戒や買い需要）"),
            ("横ばい", "上がる", "先物の上昇に隠れて、IVが上がっている"),
            ("横ばい", "下がる", "先物の下落に隠れて、IVが下がっている"),
        ]
        # 日経VI固定だけ: 見る順番と、黄緑（1限月）との組み合わせ
        order: str = ""
        if not m1:
            month_rows: list[tuple[str, str, str]] = [
                ("上がる", "上がる", "市場全体でIVが上がっている"),
                ("上がる", "横ばい", "1限月だけの動き。目先の警戒や、短期の需給の可能性"),
                ("下がる", "下がる", "市場全体でIVが下がっている"),
                ("下がる", "横ばい", "1限月だけの動き。目先の警戒が薄れた可能性"),
                ("横ばい", "動く", "2限月が中心の動き。1限月の建玉への影響は小さい"),
            ]
            order = (
                "<b>見る順番（1限月の建玉）</b><br>"
                "① 黄緑（VI1限月固定）の向き … 1限月のIVが本当に動いたか<br>"
                "② VI 1限月 と黄緑の差 … 先物のせいで動いた分はどれだけか<br>"
                "③ 自分のP・Cの線 … 自分の行使価格ではどうか<br>"
                "④ 緑（日経VI固定）の向き … 1限月だけか、2限月にも広がっているか<br>"
                "2限月の建玉なら、①を緑、②を日経VI と緑の差に置き換えます。<br><br>"
                "<b>④ 黄緑と緑の組み合わせ</b>（大きさではなく向きを比べる）"
                "<table border='1' cellspacing='0' cellpadding='4'>"
                "<tr><th>黄緑（1限月）</th><th>緑（日経VI）</th><th>読み方</th></tr>"
                + "".join(
                    f"<tr><td>{front}</td><td>{vi}</td><td>{meaning}</td></tr>"
                    for front, vi, meaning in month_rows
                )
                + "</table><br>"
            )
        return (
            "<div style='white-space:nowrap'>"
            f"<b>{name}（行使価格固定）</b>: 先物の移動分を除いた {name}（{color}の線）。<br>"
            "先物が動くと、行使価格ごとのIVが同じでもVIは動きます。そのぶんを<br>"
            f"{months}の全行使価格のIV（15分足）から計算して、{name} から引きます。<br>"
            + (
                "" if m1 else
                "1限月と2限月は、日経VI と同じく30日に補間して合わせます。<br>"
                "1限月の残存が短いほど、ほぼ2限月のIVの動きになります。<br>"
            )
            + f"{name} との差は、線を0にそろえた基準の時点から、先物が動いたせいで<br>"
            "VIが動いた分です（単位はVIのポイント）。<br><br>"
            "<b>2本の組み合わせ</b>"
            "<table border='1' cellspacing='0' cellpadding='4'>"
            f"<tr><th>{name}</th><th>{color}（固定）</th><th>意味</th></tr>"
            + "".join(
                f"<tr><td>{vi}</td><td>{fix}</td><td>{meaning}</td></tr>"
                for vi, fix, meaning in rows
            )
            + "</table><br>"
            + order
            + "全上向きの判定には入れません。"
            "</div>"
        )

    def _iv_hist_margins(self) -> dict:
        """図の余白をピクセルで決める（割合だと窓を広げるほど余白も太る）。
        右は目盛りの数字と最新値のタグの分、下は2行の時刻の分だけ。"""
        fig: Figure = self.iv_hist_fig
        w_px: float = max(1.0, fig.get_size_inches()[0] * fig.dpi)
        h_px: float = max(1.0, fig.get_size_inches()[1] * fig.dpi)
        return {
            "left": min(0.05, 4.0 / w_px),
            # 右は「-10.24 (C58.5)」のタグ（100dpi で約 98px）が切れない幅。
            # 文字は pt なので dpi に合わせて広げる。
            "right": 1.0 - min(0.3, 106.0 * fig.dpi / 100.0 / w_px),
            # 上は損益タブと同じ題名の1行の分
            "top": 1.0 - min(0.15, 22.0 * fig.dpi / 100.0 / h_px),
            "bottom": min(0.3, 36.0 / h_px),
        }

    def _sync_iv_hist_title(self) -> None:
        """IV推移の題名を損益タブと同じにする。値は毎秒動くので、図全体は
        作り直さず文字だけ差し替える。"""
        title = self._iv_hist_title
        if title is None or title.get_text() == self._pnl_title:
            return
        title.set_text(self._pnl_title)
        if self._iv_hist_tab_shown():
            self.iv_hist_canvas.draw_idle()

    def _on_iv_hist_resize(self, _event) -> None:
        """窓の大きさが変わったら余白をピクセルで合わせ直す。"""
        gs = getattr(self, "_iv_hist_gs", None)
        if gs is not None:
            gs.set_height_ratios(self._iv_hist_height_ratios())
            gs.update(**self._iv_hist_margins())
            # gs.update だけでは軸が置き直されないことがある（matplotlib 3.10）
            # ので、各パネルの位置を gridspec から明示的に入れ直す。
            for panel in self.iv_hist_fig.axes:
                spec = panel.get_subplotspec()
                if spec is not None and spec.get_gridspec() is gs:
                    panel.set_position(spec.get_position(self.iv_hist_fig))
            self.iv_hist_canvas.draw_idle()

    # 先物パネルの高さ（px）。窓の高さを変えても先物は太らず、IVが伸び縮みする。
    IV_HIST_FUT_PX: float = 375.0
    # 窓が低いときでも IV パネルに最低これだけは残す（px）
    IV_HIST_IV_MIN_PX: float = 150.0

    def _iv_hist_height_ratios(self) -> list[float]:
        """[IVパネル, 先物パネル] の高さの比。先物は IV_HIST_FUT_PX で固定。
        窓が低くて入りきらないときは、IVパネルに IV_HIST_IV_MIN_PX を残して
        先物の方を縮める（それでも足りなければ半分ずつ）。"""
        fig: Figure = self.iv_hist_fig
        h_px: float = max(1.0, fig.get_size_inches()[1] * fig.dpi)
        m: dict = self._iv_hist_margins()
        panel_px: float = max(2.0, h_px * (m["top"] - m["bottom"]))
        fut_px: float = min(
            self.IV_HIST_FUT_PX,
            max(panel_px - self.IV_HIST_IV_MIN_PX, panel_px * 0.5),
        )
        return [panel_px - fut_px, fut_px]

    def _iv_hist_now(self) -> datetime:
        """今の描画で使う「今」。描画の初めに1回だけ決める。"""
        return self._iv_hist_now_dt or datetime.now(DB_TZ)

    def _iv_hist_tab_shown(self) -> bool:
        return self.chart_tabs.currentWidget() is self.iv_hist_widget

    def _on_chart_tab_changed(self, _index: int) -> None:
        if self._iv_hist_tab_shown():
            self._iv_hist_sig = None
            self._update_iv_history_chart()

    def _on_sim_selection_changed(self) -> None:
        if self._iv_hist_tab_shown():
            self._update_iv_history_chart()

    def _market_open(self) -> bool:
        """立会中か（エントリー判定と同じ: 時刻と KBS の休場モードの両方を見る）。"""
        main_engine = getattr(self.option_engine, "main_engine", None)
        gateway = main_engine.get_gateway("KBS") if main_engine else None
        if gateway is not None and getattr(gateway, "market_closed_mode", False):
            return False
        return jpx_market_open(datetime.now())

    def _selected_option_positions(self) -> list[dict]:
        """建玉の表で選ばれている行のうち、オプションの建玉（表の並び順）。"""
        rows: list[int] = sorted({i.row() for i in self.sim_table.selectedIndexes()})
        return [
            self.sim_positions[r] for r in rows
            if 0 <= r < len(self.sim_positions)
            and self.sim_positions[r]["kind"] == "option"
        ]

    @staticmethod
    def _position_db_symbol(pos: dict) -> str:
        """DBの15分足の銘柄名。"nk-2610.JPX" のプット 38000 → "nk-2610-P-38000"。"""
        cp: str = "C" if pos["cp"] > 0 else "P"
        return f"{pos['chain_symbol'].split('.')[0]}-{cp}-{int(pos['strike'])}"

    @staticmethod
    def _position_entry_dt(pos: dict) -> datetime | None:
        """建時刻（行を作った時刻＝表の 建時刻）。DB と同じタイムゾーンで返す。"""
        text: str = pos.get("entry_time", "")
        if not text:
            return None
        try:
            dt: datetime = datetime.fromisoformat(text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.astimezone()        # 保存はローカルの naive 時刻
        return dt.astimezone(DB_TZ)

    def _load_iv_hist_bars(self, symbol: str, start: datetime) -> dict:
        """その銘柄の15分足IV(%)を start から読む。読んだぶんは覚えておき、
        次からは最後の足から読み直すだけにする（形成中の足は記録側が毎分
        上書きするので、最後の足も読み直す）。"""
        floor_start: datetime = start.replace(
            minute=start.minute - start.minute % 15, second=0, microsecond=0
        )
        now_ts: float = datetime.now().timestamp()
        cache: dict | None = self._iv_hist_cache.get(symbol)
        if cache is None or floor_start < cache["start"]:
            cache = {"start": floor_start, "ivs": {}, "last_dt": None, "loaded": 0.0}
            self._iv_hist_cache[symbol] = cache
        elif now_ts - cache["loaded"] < self.IV_HIST_DB_INTERVAL:
            return cache

        try:
            bars: list[BarData] = get_database().load_bar_data(
                symbol=symbol, exchange=Exchange.JPX, interval=Interval.MINUTE15,
                start=cache["last_dt"] or cache["start"], end=datetime.now(DB_TZ),
            )
        except Exception:
            bars = []
        for bar in bars:
            if not bar.iv or bar.iv <= 0:
                continue
            cache["ivs"][bar.datetime] = bar.iv * 100
            if cache["last_dt"] is None or bar.datetime > cache["last_dt"]:
                cache["last_dt"] = bar.datetime
        cache["loaded"] = now_ts
        return cache

    def _build_iv_hist_series(self, pos: dict, live_ok: bool) -> dict | None:
        """1本ぶんの系列。点は (時刻, 建IV比, IV%)。時刻は足の終わり（その
        時点のIV）で、先頭は建時刻の 0（＝建IV）。"""
        start: datetime | None = self._position_entry_dt(pos)
        if start is None:
            return None
        symbol: str = self._position_db_symbol(pos)
        cache: dict = self._load_iv_hist_bars(symbol, start)
        now: datetime = self._iv_hist_now()
        floor_start: datetime = start.replace(
            minute=start.minute - start.minute % 15, second=0, microsecond=0
        )

        opt: OptionData | None = pos.get("option_data")
        live_iv: float = (
            opt.mid_impv * 100 if live_ok and opt is not None and opt.mid_impv else 0.0
        )

        raw: list[tuple[datetime, float]] = []
        for bar_dt in sorted(cache["ivs"]):
            if bar_dt < floor_start:
                continue
            close_dt: datetime = bar_dt + timedelta(minutes=15)
            if close_dt > now:
                # 形成中の足: 立会中ならライブ値で置き換える
                if live_iv:
                    continue
                close_dt = now
            if close_dt <= start:
                continue
            raw.append((close_dt, cache["ivs"][bar_dt]))
        if live_iv:
            raw.append((now, live_iv))

        base: float = (pos.get("entry_iv", 0) or 0) * 100
        if not base:
            if not raw:
                return None
            base = raw[0][1]

        cp: str = "C" if pos["cp"] > 0 else "P"
        return {
            "label": f"{cp}{int(pos['strike'])} {pos['chain_symbol'].split('.')[0]}",
            "is_call": pos["cp"] > 0,
            "strike": float(pos["strike"]),
            "base": base,
            "start": start,
            "chain_symbol": pos["chain_symbol"],
            "points": [(start, 0.0, base)] + [(dt, iv - base, iv) for dt, iv in raw],
        }

    def _on_iv_hist_vi_toggled(self, *_args) -> None:
        """日経VI・全上向き・N の変更。線が同じでも描き直す。"""
        self._iv_hist_sig = None
        if self._iv_hist_tab_shown():
            self._update_iv_history_chart()

    def _on_iv_hist_reload(self) -> None:
        """DB更新: 覚えている足を捨て、DBから始めから読み直して描き直す。
        過去の足の修正・削除は、最後の足からの読み直しでは拾えないため。"""
        self._iv_hist_cache.clear()
        self._iv_hist_sig = None
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self._update_iv_history_chart()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _load_iv_hist_vi(self, symbol: str, start: datetime) -> dict:
        """先物分足の日経VI（n225_vi、%単位）を読む。基準（start 時点の値）が
        休場中の建時刻でも取れるよう、1日前から読む。読み直しは IV と同じく
        最後の足から、間隔も同じ。"""
        load_start: datetime = (start - timedelta(days=1)).replace(second=0, microsecond=0)
        now_ts: float = datetime.now().timestamp()
        cache: dict | None = self._iv_hist_cache.get(("vi", symbol))
        if cache is None or load_start < cache["start"]:
            cache = {
                "start": load_start, "ivs": {}, "ivs_m1": {}, "ohlc": {},
                "sigma_base": {},
                "last_dt": None, "loaded": 0.0,
            }
            self._iv_hist_cache[("vi", symbol)] = cache
        elif now_ts - cache["loaded"] < self.IV_HIST_DB_INTERVAL:
            return cache

        try:
            bars: list[BarData] = get_database().load_bar_data(
                symbol=symbol, exchange=Exchange.JPX, interval=Interval.MINUTE,
                start=cache["last_dt"] or cache["start"], end=datetime.now(DB_TZ),
            )
        except Exception:
            bars = []
        for bar in bars:
            # 同じ分足から先物の四本値も取る（IV推移の下の先物パネル用）
            if bar.close_price > 0 and bar.open_price > 0:
                cache["ohlc"][bar.datetime] = (
                    bar.open_price, bar.high_price, bar.low_price, bar.close_price,
                )
            vi = getattr(bar, "n225_vi", 0)
            if vi and vi > 0:
                cache["ivs"][bar.datetime] = vi
            vi_m1 = getattr(bar, "n225_vi_m1", 0)
            if vi_m1 and vi_m1 > 0:
                cache["ivs_m1"][bar.datetime] = vi_m1
            # 先物σの基準（エントリー判定と同じ: その足の前日終値と ATM IV）
            pre_close = getattr(bar, "pre_close", 0) or 0.0
            atm_iv = getattr(bar, "atm_iv", 0) or 0.0
            if pre_close > 0 and atm_iv > 0:
                cache["sigma_base"][bar.datetime] = (pre_close, atm_iv)
            if cache["last_dt"] is None or bar.datetime > cache["last_dt"]:
                cache["last_dt"] = bar.datetime
        cache["loaded"] = now_ts
        return cache

    def _iv_hist_session_start(
        self, chain_symbol: str, n: int, live_ok: bool
    ) -> datetime | None:
        """直近 n セッション目の始まり（日中 08:45 / 夜間 17:00）。1 は今の
        （休場中なら直近の）セッション。休日を数えないよう、先物の分足が
        あったセッションだけを数える。"""
        symbol: str = chain_symbol.split(".")[0]
        now: datetime = self._iv_hist_now()
        # 1営業日に2セッション（＝暦日で1セッション約0.7日）。連休をまたいでも
        # 足りるよう余分に読む。
        look: datetime = now - timedelta(days=n * 3 // 4 + 7)
        cache: dict = self._load_iv_hist_vi(symbol, look)
        keys: set = {jpx_session_key(dt) for dt in cache["ohlc"] if dt >= look}
        if live_ok:
            keys.add(jpx_session_key(now))   # まだDBに足が無い寄り直後の分
        if not keys:
            return None
        ordered: list = sorted(keys)
        trading_date, is_day = ordered[-min(n, len(ordered))]
        day_start: datetime = datetime(
            trading_date.year, trading_date.month, trading_date.day, tzinfo=DB_TZ
        )
        if is_day:
            return day_start.replace(hour=8, minute=45)
        # 夜間の取引日は翌日扱いなので、始まりは前日の 17:00
        return (day_start - timedelta(days=1)).replace(hour=17)

    def _build_iv_hist_ref_series(
        self, chain_symbol: str, start: datetime, live_ok: bool,
        d015: bool = True, d01: bool = False, fixed: bool = False,
    ) -> list[dict]:
        """今の Δ0.15 プット・Δ0.08 コール（d015）と Δ0.1 プット・Δ0.1 コール
        （d01）を start から。基準は start 後の最初の足のIV（建IV が無い扱い）。
        fixed なら前日の引けのIVを基準にする（_rebase_iv_hist_ref）。"""
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        chain: ChainData | None = portfolio.chains.get(chain_symbol)
        if chain is None:
            return []
        plan: list = []
        if d015:
            plan += [
                ("Δ0.15", "P", chain.delta002_p_strike),
                ("Δ0.08", "C", chain.delta002_c_strike),
            ]
        if d01:
            plan += [
                ("Δ0.1", "P", chain.eris_p_strike),
                ("Δ0.1", "C", chain.eris_c_strike),
            ]
        result: list[dict] = []
        for name, cp, strike in plan:
            if not strike:
                continue
            option: OptionData | None = self._find_option_by_strike(chain, cp, strike)
            if option is None:
                continue
            s: dict | None = self._build_iv_hist_series({
                "cp": option.option_type,
                "strike": option.strike_price,
                "chain_symbol": chain_symbol,
                "entry_time": start.isoformat(),
                "entry_iv": 0,
                "option_data": option,
            }, live_ok)
            if s:
                s["label"] = f"{name}{s['label']}"
                s["is_ref"] = True
                if fixed:
                    self._rebase_iv_hist_ref(s, chain_symbol, cp, strike)
                result.append(s)
        return result

    def _rebase_iv_hist_ref(
        self, s: dict, chain_symbol: str, cp: str, strike: int
    ) -> None:
        """Δ の線の0を、エントリー判定の基準固定と同じ「直近の引け」にする。

        基準IVは日足スナップショット（15:45 の引け）の同じ行使価格のIV。次の
        セッションが始まる 17:00 に0の点を置く。その行使価格の記録が無ければ
        基準を作らず、no_base を付けて点を空にする（別の基準の線を混ぜない）。
        """
        now: datetime = self._iv_hist_now()
        prev_day = self.option_engine.prev_day_option
        ref_dt: datetime | None = prev_day.get_prev_day_datetime(now)
        put_iv, call_iv, _atm = self.option_engine.get_prev_day_option_iv(
            chain_symbol.split(".")[0], OptionPrevIvType.SAME_STRIKE,
            strike if cp == "P" else 0, strike if cp == "C" else 0, 0, now,
        )
        base: float = ((put_iv if cp == "P" else call_iv) or 0.0) * 100
        if ref_dt is None or not base:
            s["no_base"] = True
            s["points"] = []
            return
        # 先頭は「始まりのIV＝0」の仮の点なので外す
        points: list = [(dt, iv - base, iv) for dt, _d, iv in s["points"][1:]]
        base_start: datetime = ref_dt.replace(
            hour=17, minute=0, second=0, microsecond=0
        )
        if s["start"] <= base_start < now:
            points = [p for p in points if p[0] != base_start]
            points.append((base_start, 0.0, base))
            points.sort(key=lambda p: p[0])
        s["base"] = base
        s["base_dt"] = ref_dt
        s["points"] = points

    def _build_iv_hist_futures(
        self, series: list[dict], live_ok: bool, start: datetime | None = None
    ) -> dict[datetime, tuple[float, float, float, float]]:
        """IV推移の横軸に合わせた先物の15分足。鍵は足の終わりの時刻（IVの点と
        同じ。形成中の足は今の時刻）。先物は一番早い建時刻の行の限月。
        start を渡せばそこから（Δ0.15P/0.08C ON のときの図の始まり）。"""
        first: dict = min(series, key=lambda s: s["start"])
        start = start or first["start"]
        symbol: str = first["chain_symbol"].split(".")[0]
        cache: dict = self._load_iv_hist_vi(symbol, start)
        floor_start: datetime = start.replace(
            minute=start.minute - start.minute % 15, second=0, microsecond=0
        )
        now: datetime = self._iv_hist_now()

        candles: dict[datetime, list[float]] = {}
        for dt in sorted(cache["ohlc"]):
            if dt < floor_start:
                continue
            o, h, low, c = cache["ohlc"][dt]
            floor: datetime = dt.replace(minute=dt.minute - dt.minute % 15)
            key: datetime = min(floor + timedelta(minutes=15), now)
            candle = candles.get(key)
            if candle is None:
                candles[key] = [o, h, low, c]
            else:
                candle[1] = max(candle[1], h)
                candle[2] = min(candle[2], low)
                candle[3] = c

        # 立会中は、形成中の足（まだDBに無い分）をティックの値で伸ばす。
        # 15分の区切り直後は、その区間の分足がまだDBに無い（最初の1分足が
        # 書かれ、読み直されるまで1分〜1分半かかる）。今のティック1つだけで
        # 足を作ると始値＝高値＝安値＝終値の平らな足になり、見えない。そこで
        # 描画のたびに見た値を区間ごとに覚えておき（始値・高値・安値）、
        # DBの分足とまとめる。
        if live_ok:
            portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
            chain: ChainData | None = portfolio.chains.get(first["chain_symbol"])
            underlying = getattr(chain, "underlying", None)
            price: float = getattr(underlying, "mid_price", 0) or 0.0
            if price:
                bucket_end: datetime = now.replace(
                    minute=now.minute - now.minute % 15, second=0, microsecond=0
                ) + timedelta(minutes=15)
                live_key: tuple = (symbol, bucket_end)
                # 終わった区間の分は捨てる（DBの分足が揃っている）
                for old in [k for k in self._iv_hist_live_ohlc if k[1] < bucket_end]:
                    del self._iv_hist_live_ohlc[old]
                live = self._iv_hist_live_ohlc.get(live_key)
                if live is None:
                    live = [price, price, price]          # 始値・高値・安値
                    self._iv_hist_live_ohlc[live_key] = live
                else:
                    live[1] = max(live[1], price)
                    live[2] = min(live[2], price)
                candle = candles.get(now)
                if candle is None:
                    candles[now] = [live[0], live[1], live[2], price]
                else:
                    # 始値はDBの分足（区間の初めから入っている）を使う
                    candle[1] = max(candle[1], live[1], price)
                    candle[2] = min(candle[2], live[2], price)
                    candle[3] = price
        return {k: tuple(v) for k, v in candles.items()}

    def _build_iv_hist_fut_sigma(
        self, series: list[dict], candles: dict
    ) -> dict[datetime, tuple[float, float]]:
        """先物σ（エントリー判定の前日比IVと同じ）を15分足ごとに。
        値は（高さ, σ）。σ = (終値 − 前日終値) / (前日終値 × ATM日率IV)、
        高さは σ × IVの1σ（ATM IV / √252）＝ 先物の前日比(%)。基準はその足の
        終わり以前で最後の分足の前日終値・ATM IV（セッションごとに変わる）。"""
        if not candles:
            return {}
        first: dict = min(series, key=lambda s: s["start"])
        symbol: str = first["chain_symbol"].split(".")[0]
        cache: dict | None = self._iv_hist_cache.get(("vi", symbol))
        bases: dict = (cache or {}).get("sigma_base", {})
        base_times: list[datetime] = sorted(bases)
        if not base_times:
            return {}
        result: dict[datetime, tuple[float, float]] = {}
        for dt, (_o, _h, _low, close) in candles.items():
            j: int = bisect.bisect_right(base_times, dt) - 1
            if j < 0:
                continue
            pre_close, atm_iv = bases[base_times[j]]
            # DB の atm_iv は年率の小数（0.23 = 23%）。点数図のσの段と同じ。
            daily: float = atm_iv / (252 ** 0.5)
            if pre_close <= 0 or daily <= 0:
                continue
            pct: float = (close - pre_close) / pre_close * 100.0
            result[dt] = (pct, (close - pre_close) / (pre_close * daily))
        return result

    def _build_iv_hist_vi_series(
        self, series: list[dict], live_ok: bool, start: datetime | None = None,
        fixed: bool = False, m1: bool = False,
    ) -> dict | None:
        """日経VIの系列（m1 なら1限月だけのVI n225_vi_m1）。始まりは選んだ行のうち一番早い建時刻で、その時刻の
        VI（それ以前で最後の分足の値）を基準VI＝0 にする。点はオプションと
        同じく15分ごと（足の終わりの時刻に、その15分で最後のVI）。
        start を渡せばそこから（Δ0.15P/0.08C ON のときの図の始まり）。
        fixed なら、エントリー判定の基準固定と同じく直近の引けの時点のVIを
        0 にする。その時点のVIが無ければ None。"""
        first: dict = min(series, key=lambda s: s["start"])
        start = start or first["start"]
        symbol: str = first["chain_symbol"].split(".")[0]      # 先物 "nk-2702"
        ref_dt: datetime | None = None
        if fixed:
            ref_dt = self.option_engine.prev_day_option.get_prev_day_datetime(
                self._iv_hist_now()
            )
            if ref_dt is None:
                return None
        # 基準の引けが始まりより前のこともある（週明けなど）ので、そこから読む
        cache: dict = self._load_iv_hist_vi(
            symbol, min(start, ref_dt) if ref_dt else start
        )
        values: dict[datetime, float] = cache["ivs_m1" if m1 else "ivs"]
        times: list[datetime] = sorted(values)
        if not times:
            return None

        # 基準VI: 建時刻以前で最後の値（無ければ建時刻後の最初の値）
        j: int = bisect.bisect_right(times, start) - 1
        start_vi: float = values[times[j]] if j >= 0 else values[times[0]]
        base: float = start_vi
        if ref_dt is not None:
            k: int = bisect.bisect_right(times, ref_dt) - 1
            if k < 0:
                return None
            base = values[times[k]]

        live_vi: float = 0.0
        if live_ok:
            portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
            chain: ChainData | None = portfolio.chains.get(first["chain_symbol"])
            tick = getattr(getattr(chain, "underlying", None), "tick", None)
            live_vi = getattr(tick, "n225_vi_m1" if m1 else "n225_vi", 0) or 0.0

        now: datetime = self._iv_hist_now()
        buckets: dict[datetime, float] = {}       # 15分足の終わり → その中で最後のVI
        for dt in times:
            if dt <= start:
                continue
            floor: datetime = dt.replace(minute=dt.minute - dt.minute % 15)
            buckets[floor + timedelta(minutes=15)] = values[dt]

        raw: list[tuple[datetime, float]] = []
        for close_dt in sorted(buckets):
            vi: float = buckets[close_dt]
            if close_dt > now:
                if live_vi:
                    continue            # 形成中: ライブ値で置き換える
                close_dt = now
            raw.append((close_dt, vi))
        if live_vi:
            raw.append((now, live_vi))

        points: list = [(start, start_vi - base, start_vi)]
        points += [(dt, v - base, v) for dt, v in raw]
        if ref_dt is not None:
            # 引けの次のセッションが始まる 17:00 に0の点を置く（Δ の線と同じ）
            base_start: datetime = ref_dt.replace(
                hour=17, minute=0, second=0, microsecond=0
            )
            if start <= base_start < now:
                points = [p for p in points if p[0] != base_start]
                points.append((base_start, 0.0, base))
                points.sort(key=lambda p: p[0])

        return {
            "label": self.IV_HIST_VI_M1_LABEL if m1 else "日経VI",
            "is_vi": True,
            "is_vi_m1": m1,
            "is_call": False,
            "color": self.IV_HIST_VI_M1_COLOR if m1 else self.IV_HIST_VI_COLOR,
            "base": base,
            "base_dt": ref_dt,
            "start": start,
            "chain_symbol": first["chain_symbol"],
            "points": points,
        }

    @staticmethod
    def _smile_vi(
        strikes: np.ndarray, ivs: np.ndarray, forwards: np.ndarray, years: np.ndarray
    ) -> np.ndarray:
        """行使価格ごとのIVと先物価格から、1限月ぶんのVI(%)を計算する。

        ivs は 時刻×行使価格（小数）、forwards・years は各時刻の先物価格と
        残存（年）。式は日経VIと同じ、OTMのオプション価格を 1/K² で重み付け
        した分散の合計。
        """
        # 行使価格の刻み（1000円）のままだと先物が動いたときに誤差が出るので、
        # IVを間の行使価格へ直線で補って細かくする
        grid = np.arange(strikes[0], strikes[-1] + 1, 125.0)
        ivs = np.array([np.interp(grid, strikes, row) for row in ivs])
        forward = forwards[:, None]
        k0 = grid[np.searchsorted(grid, forwards, side="right") - 1][:, None]
        vol = ivs * np.sqrt(years)[:, None]
        d1 = np.log(forward / grid) / vol + vol / 2
        call = forward * ndtr(d1) - grid * ndtr(d1 - vol)
        put = call - forward + grid
        price = np.where(grid < k0, put, np.where(grid > k0, call, (call + put) / 2))
        variance = (
            2 * (np.gradient(grid) / grid ** 2 * price).sum(axis=1)
            - (forward / k0 - 1)[:, 0] ** 2
        ) / years
        return np.sqrt(np.maximum(variance, 0.0)) * 100

    def _build_iv_hist_vi_fix_series(
        self, series: list[dict], live_ok: bool, start: datetime | None = None,
        fixed: bool = False, m1: bool = False,
    ) -> dict | None:
        """日経VI（m1 なら VI 1限月）から先物の移動分を除いた系列（行使価格固定）。

        先物が動くと、行使価格ごとのIVが同じでも、IVカーブ上の測る位置が
        ずれてVIが動く。そのぶんを各時刻のIVカーブ（全行使価格の15分足IV）で
            移動分 = VI(その時刻の先物) − VI(0の時点の先物)
        と計算し、記録されたVIから引く。計算したVIの水準は記録値と少し
        ずれるが、差し引きなので打ち消される。日経VI は1限月と2限月の
        それぞれで計算し、日経VI と同じく30日に補間してから差を取る。
        始まりと0の取り方は元のVIの線と同じ。
        """
        result: dict | None = self._build_iv_hist_vi_series(
            series, live_ok, start, fixed, m1=m1
        )
        if result is None:
            return None
        now: datetime = self._iv_hist_now()

        # まだ満期を過ぎていない限月を近い順に。1限月だけ、または2限月まで
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        fronts: list[tuple[datetime, ChainData]] = []
        for c in portfolio.chains.values():
            option: OptionData | None = next(iter(c.options.values()), None)
            if (
                option and option.option_expiry
                and option.option_expiry.date() >= now.date()
            ):
                fronts.append((option.option_expiry, c))
        fronts.sort(key=lambda f: f[0])
        need: int = 1 if m1 else 2
        if len(fronts) < need:
            return None

        months: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for i, (expiry, chain) in enumerate(fronts[:need]):
            # 標的が1限月と同じ先物なら、その値は2限月の先物価格ではない
            own_tick: bool = i == 0 or (
                getattr(chain, "underlying", None)
                is not getattr(fronts[0][1], "underlying", None)
            )
            month = self._iv_hist_smile_vis(chain, expiry, result, live_ok, own_tick)
            if month is None:
                return None
            months.append(month)

        if m1:
            _years, moved_vi, base_vi = months[0]
        else:
            # 30日への補間（分散×残存 で直線）。1限月が30日より長いときは1限月だけ
            t1, moved1, base1 = months[0]
            t2, moved2, base2 = months[1]
            t30: float = 30 / ANNUAL_DAYS
            w1 = np.clip((t2 - t30) / (t2 - t1), 0.0, 1.0)
            target = np.maximum(t1, t30)
            moved_vi, base_vi = (
                np.sqrt((w1 * t1 * v1 ** 2 + (1 - w1) * t2 * v2 ** 2) / target)
                for v1, v2 in ((moved1, moved2), (base1, base2))
            )

        # 引けの次の 17:00 に置いた0の点は、0のまま
        points: list = [
            (dt, d, v) if d == 0.0 and v == result["base"] and (
                dt == result["start"] or result["base_dt"]
                and dt == result["base_dt"].replace(hour=17, minute=0)
            ) else (dt, d - float(m), v - float(m))
            for (dt, d, v), m in zip(result["points"], moved_vi - base_vi)
        ]
        result.update({
            "label": self.IV_HIST_VI_M1_FIX_LABEL if m1 else self.IV_HIST_VI_FIX_LABEL,
            "is_vi_m1": False,
            "is_vi_fix": True,
            "color": self.IV_HIST_VI_M1_FIX_COLOR if m1 else self.IV_HIST_VI_FIX_COLOR,
            "points": points,
        })
        return result

    def _iv_hist_smile_vis(
        self, chain: ChainData, expiry: datetime, vi_series: dict, live_ok: bool,
        own_tick: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """1限月ぶんのIVカーブから、vi_series の各点の時刻について
        (残存（年）, その時刻の先物でのVI, 0の時点の先物でのVI) を返す。
        own_tick が False なら、ライブの先物価格は使わずDBの最後の分足を使う。"""
        start: datetime = vi_series["start"]
        base_dt: datetime = vi_series["base_dt"] or start
        now: datetime = self._iv_hist_now()

        # 先物価格: 0の時点（それ以前で最後の分足）と、各点の時刻
        ohlc: dict = self._load_iv_hist_vi(
            chain.chain_symbol.split(".")[0], min(start, base_dt)
        )["ohlc"]
        fut_dts: list[datetime] = sorted(ohlc)
        if not fut_dts:
            return None
        base_forward: float = ohlc[
            fut_dts[max(bisect.bisect_right(fut_dts, base_dt) - 1, 0)]
        ][3]

        # 行使価格ごとのIV: 先物より下はプット、上はコール（OTM側）
        load_start: datetime = min(start, base_dt) - timedelta(days=1)
        columns: list[tuple[float, dict, float]] = []     # (行使価格, 15分足IV, ライブIV)
        for options, is_put in ((chain.puts, True), (chain.calls, False)):
            for option in options.values():
                strike: float = option.strike_price
                if (strike <= base_forward) != is_put:
                    continue
                symbol: str = self._position_db_symbol({
                    "cp": option.option_type, "strike": strike,
                    "chain_symbol": chain.chain_symbol,
                })
                ivs: dict = self._load_iv_hist_bars(symbol, load_start)["ivs"]
                if ivs:
                    live: float = (option.mid_impv or 0.0) * 100 if live_ok else 0.0
                    columns.append((strike, ivs, live))
        columns.sort(key=lambda col: col[0])
        bar_dts: list[datetime] = sorted({
            dt for _k, ivs, _l in columns for dt in ivs if dt >= load_start
        })
        if not bar_dts:
            return None

        # 時刻×行使価格の表。最後の行は今（ライブ）
        table = np.array([
            [ivs.get(dt, np.nan) for _k, ivs, _l in columns] for dt in bar_dts
        ] + [[live or np.nan for _k, _ivs, live in columns]])
        # 気配が欠けた行使価格は直前の値で埋める
        for i in range(1, len(table)):
            table[i] = np.where(np.isnan(table[i]), table[i - 1], table[i])

        tick = getattr(getattr(chain, "underlying", None), "tick", None)
        live_price: float = (
            (getattr(tick, "last_price", 0) or 0.0) if live_ok and own_tick else 0.0
        )

        # 各点（足の終わりの時刻）に、その足のIVカーブと先物の終値を合わせる
        rows: list[int] = []
        forwards: list[float] = []
        years: list[float] = []
        for dt, _d, _v in vi_series["points"]:
            if dt == now and live_ok:
                rows.append(len(bar_dts))
            else:
                rows.append(max(bisect.bisect_left(bar_dts, dt) - 1, 0))
            if dt <= base_dt:
                # 0の時点（先頭の点）は動いていない
                forwards.append(base_forward if dt == base_dt else ohlc[
                    fut_dts[max(bisect.bisect_right(fut_dts, dt) - 1, 0)]
                ][3])
            elif dt == now and live_price:
                forwards.append(live_price)
            else:
                forwards.append(ohlc[
                    fut_dts[max(bisect.bisect_left(fut_dts, dt) - 1, 0)]
                ][3])
            # 残存はIVの逆算（calculate_days_to_expiry）と同じ数え方
            days: float = (expiry - dt.replace(tzinfo=None)).total_seconds() / 86400 + 1
            years.append(max(days, 1 / 24) / ANNUAL_DAYS)

        # 最初の点からIVのある行使価格だけを使う（途中で増えた分で段差を作らない）
        used = ~np.isnan(table[min(rows)])
        strikes = np.array([k for k, _ivs, _l in columns], dtype=float)[used]
        if (
            len(strikes) < 2
            or min(forwards + [base_forward]) <= strikes[0]
            or max(forwards + [base_forward]) >= strikes[-1]
        ):
            return None
        smiles = table[rows][:, used] / 100
        years_arr = np.array(years)
        return (
            years_arr,
            self._smile_vi(strikes, smiles, np.array(forwards), years_arr),
            self._smile_vi(strikes, smiles, np.full(len(rows), base_forward), years_arr),
        )

    def _update_iv_history_chart(self) -> None:
        """IV推移タブを描く。中身が前回と同じなら描き直さない（毎秒の更新用）。"""
        # 1回の描画で全系列が同じ「今」を使う（ライブの点が同じ横位置に並ぶ）
        self._iv_hist_now_dt = datetime.now(DB_TZ)
        positions: list[dict] = self._selected_option_positions()
        live_ok: bool = self._market_open()
        series: list[dict] = [
            s for s in (self._build_iv_hist_series(p, live_ok) for p in positions) if s
        ]
        # Δ0.15P/0.08C: 直近 N セッションの始まりから今の Δ0.15P・Δ0.08C を
        # 重ね、図の始まりもそこにそろえる。それより前に建てた行は、そこから
        # 後ろの点だけを出す（建IV比のまま）。
        chart_start: datetime | None = None
        ref015_on: bool = self.iv_hist_ref_check.isChecked()
        ref01_on: bool = self.iv_hist_ref01_check.isChecked()
        ref_on: bool = ref015_on or ref01_on
        fixed_on: bool = self.iv_hist_ref_fixed_check.isChecked()
        ref_fixed: bool = ref_on and fixed_on
        # 重ねるVI: (1限月だけか, 名前)
        vi_lines: list[tuple[bool, str]] = []
        if self.iv_hist_vi_check.isChecked():
            vi_lines.append((False, "日経VI"))
        if self.iv_hist_vi_m1_check.isChecked():
            vi_lines.append((True, self.IV_HIST_VI_M1_LABEL))
        # 先物の移動分を除いたVI（行使価格固定）
        vi_fix_lines: list[tuple[bool, str]] = []
        if self.iv_hist_vi_fix_check.isChecked():
            vi_fix_lines.append((False, self.IV_HIST_VI_FIX_LABEL))
        if self.iv_hist_vi_m1_fix_check.isChecked():
            vi_fix_lines.append((True, self.IV_HIST_VI_M1_FIX_LABEL))
        vi_fixed: bool = fixed_on and bool(vi_lines or vi_fix_lines)
        no_base: list[str] = []         # 前日の引けの値が無くて出せない線
        ref_n: int = self.iv_hist_ref_sessions_combo.currentData()
        if ref_on:
            ref_chain: str = (
                series[0]["chain_symbol"] if series
                else positions[0]["chain_symbol"] if positions
                else (self.sim_month_combo.currentData() or "")
            )
            if ref_chain:
                chart_start = self._iv_hist_session_start(ref_chain, ref_n, live_ok)
            if chart_start is not None:
                trimmed: list[dict] = []
                for s in series:
                    points: list = [p for p in s["points"] if p[0] >= chart_start]
                    if points:
                        s["points"] = points
                        trimmed.append(s)
                refs: list[dict] = self._build_iv_hist_ref_series(
                    ref_chain, chart_start, live_ok, ref015_on, ref01_on, ref_fixed
                )
                no_base = [s["label"] for s in refs if s.get("no_base")]
                series = trimmed + [s for s in refs if s["points"]]
        # 先物の15分足（VIを足す前の、オプションの系列で一番早い建時刻から）
        candles: dict = (
            self._build_iv_hist_futures(series, live_ok, chart_start) if series else {}
        )
        fut_sigma: dict = (
            self._build_iv_hist_fut_sigma(series, candles)
            if series and self.iv_hist_fut_sigma_check.isChecked() else {}
        )
        if series:
            # 始まりはオプションの系列で決めるので、VIを足す前の並びを渡す
            vi_series: list[dict] = []
            for m1, vi_label in vi_lines:
                s = self._build_iv_hist_vi_series(
                    series, live_ok, chart_start, vi_fixed, m1
                )
                if s:
                    vi_series.append(s)
                elif vi_fixed:
                    no_base.append(vi_label)
            for m1, vi_label in vi_fix_lines:
                s = self._build_iv_hist_vi_fix_series(
                    series, live_ok, chart_start, vi_fixed, m1
                )
                if s:
                    vi_series.append(s)
                elif vi_fixed:
                    no_base.append(vi_label)
            series = series + vi_series
        signature: tuple = tuple(
            (s["label"], s["base"], tuple(s["points"])) for s in series
        ) + (
            (self.iv_hist_up_check.isChecked(), self.iv_hist_up_spin.value()),
            (self.iv_hist_vi_trend_check.isChecked(), self.iv_hist_vi_trend_spin.value()),
            self.iv_hist_iv_trend_check.isChecked(),
            (ref015_on, ref01_on, ref_n, chart_start, ref_fixed, tuple(no_base)),
            tuple(sorted(candles.items())),
            tuple(sorted(fut_sigma.items())),
        )
        if signature == self._iv_hist_sig:
            return
        self._iv_hist_sig = signature

        fig: Figure = self.iv_hist_fig
        fig.clear()
        self._iv_hist_vline = []
        self._iv_hist_series = series
        self._iv_hist_times = []
        self._iv_hist_up = []
        self._iv_hist_candles = {}
        self._iv_hist_fut_sigma = {}

        if not series:
            ax = fig.add_subplot(111)
            ax.axis("off")
            message: str = (
                "建玉の表でオプションの行を選んでください（複数選択可）"
                if not positions and not ref_on else
                "前日の引けのIVがありません: " + "、".join(no_base) if no_base else
                "IVのデータがありません（建時刻・DBの15分足を確認してください）"
            )
            ax.text(0.5, 0.5, message, ha="center", va="center",
                    color="#888888", fontsize=12)
            self._iv_hist_title = ax.set_title(self._pnl_title, fontsize=10, pad=4)
            self.iv_hist_canvas.draw_idle()
            self.iv_hist_label.setText(
                "建玉の表でオプションの行を選ぶと、建時刻からのIVの動きを表示します"
            )
            return

        # 横軸は時刻の並び（エントリー判定と同じく、休場の時間を詰める）
        # 先物の足の時刻も入れる（オプションの15分足が抜けている所も詰まらない）
        times: list[datetime] = sorted(
            {dt for s in series for dt, _d, _iv in s["points"]} | set(candles)
        )
        index: dict[datetime, int] = {dt: i for i, dt in enumerate(times)}
        self._iv_hist_times = times
        self._iv_hist_candles = candles
        self._iv_hist_fut_sigma = fut_sigma

        # 上: 建IV比IV、下: 先物（同じ横軸、隙間なし。エントリー判定と同じ積み方）
        gs = fig.add_gridspec(
            2, 1, height_ratios=self._iv_hist_height_ratios(), hspace=0.0,
            **self._iv_hist_margins()
        )
        self._iv_hist_gs = gs
        ax = fig.add_subplot(gs[0, 0])
        ax_fut = fig.add_subplot(gs[1, 0], sharex=ax)
        for panel in (ax, ax_fut):
            panel.yaxis.tick_right()
            panel.yaxis.set_label_position("right")

        # セッションの変わり目（日中 08:45 / 夜間 17:00 の開始）に縦線。
        # カーソルの縦線（灰色の破線）と見分けられるよう、実線にして明るくする。
        # 日中開始は明るいグレー、夜間開始はくすんだ黄色。夜間の黄色は
        # コールの黄（#ffff00）より暗く彩度を落として、IV の線と区別する。
        for i in range(1, len(times)):
            if jpx_session_key(times[i]) != jpx_session_key(times[i - 1]):
                day: bool = jpx_session_key(times[i])[1]
                for panel in (ax, ax_fut):
                    panel.axvline(
                        i - 0.5, color="#c8c8c8" if day else "#c8b040",
                        linewidth=1.2, linestyle="-", alpha=0.8, zorder=1,
                    )

        self._draw_iv_hist_futures(ax_fut, candles, index)

        all_values: list[float] = []
        handles: list = []
        call_n: int = 0
        put_n: int = 0
        # × の大きさ。点が多いほど小さくして、隣とつぶれないようにする
        mark_size: float = min(7.0, max(4.0, 7.0 * (60 / max(len(times), 1)) ** 0.5))
        for s in series:
            if s.get("is_vi"):
                color: str = s["color"]
            elif s["is_call"]:
                color = self.IV_HIST_CALL_COLORS[call_n % len(self.IV_HIST_CALL_COLORS)]
                call_n += 1
            else:
                color = self.IV_HIST_PUT_COLORS[put_n % len(self.IV_HIST_PUT_COLORS)]
                put_n += 1
            s["color"] = color
            xs: list[int] = [index[dt] for dt, _d, _iv in s["points"]]
            ys: list[float] = [d for _dt, d, _iv in s["points"]]
            all_values.extend(ys)
            # Δ0.15P/0.08C の線は破線（選んだ建玉の線と見分ける）
            line_style: str = "--" if s.get("is_ref") else "-"
            # 線は少し薄くして、15分足ごとの点（×）を目立たせる
            ax.plot(xs, ys, color=color, linewidth=2.0, linestyle=line_style,
                    alpha=0.7, zorder=2.5)
            # 点は ×。同じ色の線に埋もれないよう、太くして黒で縁取る
            ax.plot(xs, ys, linestyle="none", color=color,
                    marker="x", markersize=mark_size, markeredgewidth=1.6,
                    path_effects=[withStroke(linewidth=3.6, foreground="#000000")],
                    zorder=2.55)
            # 建時刻（線の始まり）は白抜きの丸。図の始まりより前に建てて
            # 頭を切った線には付けない。
            if s["points"][0][0] == s["start"]:
                ax.plot([xs[0]], [ys[0]], linestyle="none", marker="o",
                        markersize=mark_size + 4,
                        markerfacecolor="none", markeredgecolor=color,
                        markeredgewidth=1.2, zorder=2.6)
            # 最新値は右の目盛りの位置にタグで出す。オプションは行使価格を
            # 千円単位で、P/C を頭にして後ろに付ける（+0.24 (P58)、-10.24 (C65)。
            # 58500 なら (P58.5)）
            tag_text: str = f"{ys[-1]:+.2f}"
            if s.get("strike"):
                tag_text += f" ({'C' if s['is_call'] else 'P'}{s['strike'] / 1000:g})"
            ax.annotate(
                tag_text,
                xy=(1.0, ys[-1]), xycoords=ax.get_yaxis_transform(),
                xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", color="#101418", fontsize=9,
                bbox=dict(boxstyle="square,pad=0.25", fc=color, ec="none"),
                annotation_clip=False, zorder=6,
            )
            handles.append(Line2D(
                [], [], color=color, linewidth=2.0, linestyle=line_style,
                marker="x", markersize=6, markeredgewidth=1.6,
                label=(
                    f"{s['label']}  {'基準VI' if s.get('is_vi') else '基準IV'} "
                    f"{s['base']:.2f}%"
                    + (
                        f"（{s['base_dt'].strftime('%m/%d %H:%M')} 引け）"
                        if s.get("base_dt") else
                        f"（{s['start'].strftime('%m/%d %H:%M')}）"
                    )
                ),
            ))
        for label in no_base:
            handles.append(Line2D(
                [], [], linestyle="none", label=f"{label}  前日の引けの値なし",
            ))

        # ---- 先物σ（エントリー判定の前日比IVと同じ黄の線）
        # 高さは σ × IVの1σ（＝先物の前日比%）。前日終値はセッションごとに
        # 変わるので、変わり目で線を切る（つなぐと段差が縦線に見える）。
        if fut_sigma:
            sig_times: list[datetime] = sorted(fut_sigma)
            sx: list[float] = []
            sy: list[float] = []
            prev_key: tuple | None = None
            for dt in sig_times:
                key: tuple = jpx_session_key(dt)
                if prev_key is not None and key != prev_key:
                    sx.append(index[dt] - 0.5)
                    sy.append(float("nan"))
                prev_key = key
                sx.append(index[dt])
                sy.append(fut_sigma[dt][0])
            ax.plot(sx, sy, color="#ffff00", linewidth=1.5, linestyle="-",
                    alpha=0.9, zorder=2.4)
            ax.plot(sx, sy, linestyle="none", color="#ffff00",
                    marker=".", markersize=3.0, zorder=2.4)
            all_values.extend(v for v, _sig in fut_sigma.values())
            last_y, last_sigma = fut_sigma[sig_times[-1]]
            handles.append(Line2D(
                [], [], color="#ffff00", linewidth=1.5, marker=".", markersize=3.0,
                label=f"先物σ {last_sigma:+.2f}（高さ＝前日比%）",
            ))

        # ---- 日経VI・VI 1限月 の曲線の回帰（天井・底と現在のトレンド）
        vi_proj: int = 0
        if self.iv_hist_vi_trend_check.isChecked():
            # 日経VI と VI 1限月 のそれぞれに引く（出している線だけ）
            for vi_s in (s for s in series if s.get("is_vi")):
                vi_result: tuple[int, int] | None = self._draw_iv_hist_vi_trend(
                    ax,
                    [index[dt] for dt, _d, _iv in vi_s["points"]],
                    [d for _dt, d, _iv in vi_s["points"]],
                    all_values,
                )
                if vi_result is None:
                    continue
                tops_n, bottoms_n = vi_result
                handles.append(Line2D(
                    [], [], color="#ffffff", linewidth=2.0, linestyle=":",
                    label=(
                        f"{vi_s['label']} 回帰曲線"
                        f"（幅{self.iv_hist_vi_trend_spin.value()}点）"
                        f"▼天井{tops_n} ▲底{bottoms_n}"
                    ),
                ))

        # ---- 描いたプット・コールの線にも同じ曲線の回帰（色・線種も同じ）
        if self.iv_hist_iv_trend_check.isChecked():
            iv_tops: int = 0
            iv_bottoms: int = 0
            drawn: int = 0
            for s in series:
                if s.get("is_vi"):
                    continue
                result = self._draw_iv_hist_vi_trend(
                    ax,
                    [index[dt] for dt, _d, _iv in s["points"]],
                    [d for _dt, d, _iv in s["points"]],
                    all_values,
                )
                if result is None:
                    continue
                drawn += 1
                iv_tops += result[0]
                iv_bottoms += result[1]
            # 先物σの線にも引く。前日終値が変わるセッションの変わり目で線が
            # 切れているので、回帰もセッションごとに分ける（段差をならさない）。
            sessions: dict[tuple, list[datetime]] = {}
            for dt in sorted(fut_sigma):
                sessions.setdefault(jpx_session_key(dt), []).append(dt)
            fut_drawn: bool = False
            for dts in sessions.values():
                pcts = np.array([fut_sigma[dt][0] for dt in dts])
                sigs = np.array([fut_sigma[dt][1] for dt in dts])
                nonzero = pcts != 0
                if not nonzero.any():
                    continue
                # 高さ（前日比%）→ σ の倍率。前日比0の点は割れないので中央値で代える
                scale = np.full(len(dts), float(np.median(sigs[nonzero] / pcts[nonzero])))
                scale[nonzero] = sigs[nonzero] / pcts[nonzero]
                result = self._draw_iv_hist_vi_trend(
                    ax, [index[dt] for dt in dts], pcts.tolist(), all_values,
                    label_scale=scale,
                )
                if result is None:
                    continue
                fut_drawn = True
                iv_tops += result[0]
                iv_bottoms += result[1]
            drawn += fut_drawn
            if drawn:
                handles.append(Line2D(
                    [], [], color="#ffffff", linewidth=2.0, linestyle=":",
                    label=(
                        f"IV回帰曲線（幅{self.iv_hist_vi_trend_spin.value()}点・"
                        f"{drawn}本）▼天井{iv_tops} ▲底{iv_bottoms}"
                    ),
                ))

        # ---- 全上向き: 表示中の線がすべて N 点前より上がっている時間帯を塗る。
        # 塗りの始まりが「そろって上がり出した」所（買いの目安）、終わりが
        # 「どれかが上がらなくなった」所（決済の目安）。
        self._iv_hist_up = []
        if self.iv_hist_up_check.isChecked():
            up: list[bool] = self._iv_hist_up_mask(
                # 行使価格固定のVIは参考の線なので判定に入れない
                [s for s in series if not s.get("is_vi_fix")],
                index, len(times), self.iv_hist_up_spin.value()
            )
            self._iv_hist_up = up
            i = 0
            while i < len(up):
                if not up[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(up) and up[j + 1]:
                    j += 1
                for panel in (ax, ax_fut):
                    panel.axvspan(i - 0.5, j + 0.5, color="#00ff80", alpha=0.2,
                                  linewidth=0, zorder=0.5)
                # 始まり（▲）と終わり（▼）。終わりは最後の点まで続いているなら
                # まだ上向き中なので付けない。
                ax.annotate("▲", xy=(i - 0.5, 0), xycoords=("data", "axes fraction"),
                            xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", color="#00ff80",
                            fontsize=8, zorder=4)
                if j < len(up) - 1:
                    ax.annotate("▼", xy=(j + 0.5, 0), xycoords=("data", "axes fraction"),
                                xytext=(0, 2), textcoords="offset points",
                                ha="center", va="bottom", color="#ff6060",
                                fontsize=8, zorder=4)
                i = j + 1
            handles.append(Patch(
                facecolor=to_rgba("#00ff80", 0.25), edgecolor="none",
                label=f"全上向き（N={self.iv_hist_up_spin.value()}点前比）",
            ))

        # ±0.5σ・±1.0σ（エントリー判定・株価チャートと同じ。1σ = ATM IV / √252）。
        # 先頭の系列の限月の、今のATM IVで引く。どちらも常に見えるよう縦軸に入れる。
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        chain: ChainData | None = portfolio.chains.get(series[0]["chain_symbol"])
        atm_iv: float = 0.0
        if chain is not None and chain.atm_index:
            atm_call = chain.calls.get(chain.atm_index)
            atm_put = chain.puts.get(chain.atm_index)
            ivs = [o.mid_impv for o in (atm_call, atm_put) if o is not None and o.mid_impv]
            if ivs:
                atm_iv = sum(ivs) / len(ivs) * 100
        if atm_iv:
            sigma_1: float = atm_iv / (252 ** 0.5)
            for n_sigma in (1.0, 0.5, -0.5, -1.0):
                y: float = n_sigma * sigma_1
                text: str = f"{n_sigma:+.1f}σ"
                ax.axhline(y, color="#ffffff", linewidth=1.0, linestyle="--",
                           alpha=0.75, zorder=3)
                ax.annotate(
                    text, xy=(0, y), xytext=(6, 0), textcoords="offset points",
                    color="#dddddd", fontsize=8, va="center", ha="left", zorder=4,
                )
                all_values.append(y)
            # σの段のIVポイントを右のY軸にも出す（例: +0.5σ の高さに +0.72）。
            # 近すぎるふつうの目盛りは SigmaGapLocator が抜く。
            sigma_levels: list[float] = [
                n_sigma * sigma_1 for n_sigma in (-1.0, -0.5, 0.5, 1.0)
            ]
            ax.yaxis.set_major_locator(SigmaGapLocator(sigma_levels))
            ax.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator(sigma_levels))
            ax.yaxis.set_minor_formatter(
                matplotlib.ticker.FuncFormatter(lambda v, _pos: f"{v:+.2f}")
            )
            ax.tick_params(axis="y", which="minor", labelsize=8, length=5,
                           color="#ffffff", labelcolor="#ffffff")

        # 0の線（＝建IV）: エントリー判定と同じ灰色の実線
        ax.axhline(0, color="#aaaaaa", linewidth=1.5, linestyle="-", zorder=2.8)

        span: float = max((abs(v) for v in all_values), default=1.0) or 1.0
        lo_v: float = min(all_values, default=0.0)
        hi_v: float = max(all_values, default=0.0)
        ax.set_ylim(min(0.0, lo_v) - span * 0.12, max(0.0, hi_v) + span * 0.25)
        # 先物σの札は右の目盛りの外に、σの値で（エントリー判定と同じ）。
        # 軸の外なら端で止めて矢印を付ける。
        if fut_sigma:
            last_y, last_sigma = fut_sigma[max(fut_sigma)]
            tag_text: str = f"{last_sigma:+.2f}σ"
            tag_y: float = last_y
            iv_y0, iv_y1 = ax.get_ylim()
            if last_y > iv_y1:
                tag_y, tag_text = iv_y1, f"↑{tag_text}"
            elif last_y < iv_y0:
                tag_y, tag_text = iv_y0, f"↓{tag_text}"
            ax.annotate(
                tag_text,
                xy=(1.0, tag_y), xycoords=ax.get_yaxis_transform(),
                xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", color="#ffff00", fontsize=8,
                bbox=dict(boxstyle="square,pad=0.2", fc="#101418", ec="none"),
                annotation_clip=False, zorder=6,
            )
        # VI回帰の予測の分だけ右へ広げる（その先に時刻は無いので目盛りは出ない）
        ax.set_xlim(-0.5, max(len(times) - 0.5, 0.5) + vi_proj)

        step: int = max(1, math.ceil(len(times) / 8))
        ticks: list[int] = list(range(0, len(times), step))
        ax_fut.set_xticks(ticks)
        tick_labels = ax_fut.set_xticklabels(
            [times[i].strftime("%m/%d\n%H:%M") for i in ticks], fontsize=8
        )
        # 左の余白は詰めてあるので、先頭の時刻は左寄せにして切れないようにする
        if tick_labels:
            tick_labels[0].set_horizontalalignment("left")

        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, labelbottom=False)
        ax.grid(True, axis="y", alpha=0.12)
        for spine in ("top", "left"):
            ax.spines[spine].set_visible(False)
        # 損益タブと同じ題名（チェックした建玉の合計のギリシャ・IV差）
        self._iv_hist_title = ax.set_title(self._pnl_title, fontsize=10, pad=4)
        # 軸の説明は図の外に余白を取るので、パネルの中に小さく置く
        ax.text(
            0.995, 0.99,
            "建IV比IV（建時刻のIVを0）"
            + (
                "　" + "・".join(
                    name for name, on in (("Δの線", ref_fixed), ("VI", vi_fixed))
                    if on
                ) + ": 前日比（前日の引けを0・基準固定）"
                if ref_fixed or vi_fixed else ""
            ),
            transform=ax.transAxes, ha="right", va="top",
            color="#aaaaaa", fontsize=8, zorder=4,
        )
        ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.6,
                  ncol=2, handlelength=1.2, columnspacing=1.0)

        # カーソルの縦線は上下のパネルに1本ずつ
        self._iv_hist_vline = [
            panel.axvline(0, color="gray", linewidth=0.8, linestyle="--",
                          visible=False, zorder=5)
            for panel in (ax, ax_fut)
        ]
        # 描き直しで縦線が作り直されるので、カーソルを残している間は元の時刻に戻す
        if self._iv_hist_cursor_dt is not None:
            self._show_iv_hist_cursor(self._iv_hist_nearest_index(self._iv_hist_cursor_dt))
        else:
            self._set_iv_hist_label(len(times) - 1)
        self.iv_hist_canvas.draw_idle()

    @staticmethod
    def _loess(x: np.ndarray, y: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
        """局所2次の重み付き最小二乗（LOESS）。各点で近い width 点に
        tricube の重みを付けて y = a + b·dx + c·dx² を当てはめ、その点の値 a と
        傾き b を返す。直線と違い、山・谷を通る曲線になる。"""
        n: int = len(x)
        q: int = min(n, max(4, width))
        fit = np.empty(n)
        slope = np.empty(n)
        for i in range(n):
            d = np.abs(x - x[i])
            h: float = float(np.partition(d, q - 1)[q - 1]) or 1.0
            w = np.clip(1 - (d / (h * 1.0001)) ** 3, 0, None) ** 3
            sel = w > 0
            dx = x[sel] - x[i]
            sw = np.sqrt(w[sel])
            deg: int = 2 if sel.sum() >= 4 else 1
            A = np.vander(dx, deg + 1, increasing=True) * sw[:, None]
            coef, *_ = np.linalg.lstsq(A, y[sel] * sw, rcond=None)
            fit[i] = coef[0]
            slope[i] = coef[1]
        return fit, slope

    def _draw_iv_hist_vi_trend(
        self, ax, xs: list[int], ys: list[float], all_values: list[float],
        label_scale: np.ndarray | None = None,
    ) -> tuple[int, int] | None:
        """日経VI の曲線の回帰（LOESS）で、天井・底と現在のトレンドを描く。

        - 曲線: 図の始まりからの全点に、幅（VI回帰の「幅」）ごとの局所2次の
          重み付き最小二乗を当てた滑らかな線。山・谷を通る。
        - 天井▼・底▲: 曲線の向きが変わった所。直前の山・谷から曲線の値幅
          （残差σ と 曲線の値幅の8% の大きい方）以上戻した所だけ（小さな揺れは省く）。
        日経VI・VI 1限月・プット・コール・先物σの線に使う。凡例は呼び出し側で付ける。
        label_scale は天井・底の数字に掛ける点ごとの倍率（先物σは高さが
        前日比%なので、これで σ に直して「σ」を付ける）。
        戻り値は（天井の数, 底の数）。点が少なくて引けないときは None。
        """
        x = np.asarray(xs, dtype=float)
        y = np.asarray(ys, dtype=float)
        ok = ~np.isnan(y)
        x, y = x[ok], y[ok]
        scale: np.ndarray = np.ones(len(x)) if label_scale is None else label_scale[ok]
        unit: str = "" if label_scale is None else "σ"
        n: int = len(x)
        if n < 6 or np.ptp(x) == 0:
            return None

        # 曲線は白の点線（日経VI のマゼンタの実線と見分ける）
        color: str = "#ffffff"
        width: int = self.iv_hist_vi_trend_spin.value()
        fit, _slope = self._loess(x, y, width)
        ax.plot(x, fit, color=color, linewidth=2.0, linestyle=":",
                alpha=0.9, zorder=2.56)

        # ---- 天井・底（ジグザグ: 直前の極値から thr 以上戻したら確定）
        sd: float = float(np.std(y - fit))
        thr: float = max(sd, float(np.ptp(fit)) * 0.08, 1e-9)
        tops: list[int] = []
        bottoms: list[int] = []
        hi_i: int = 0
        lo_i: int = 0
        ext_i: int = 0
        trend: int = 0          # +1 上昇中、-1 下落中、0 まだ決まらない
        for i in range(1, n):
            if trend == 0:
                if fit[i] > fit[hi_i]:
                    hi_i = i
                if fit[i] < fit[lo_i]:
                    lo_i = i
                if fit[hi_i] - fit[lo_i] >= thr:
                    if hi_i > lo_i:         # 先に谷、いまは上昇中
                        if lo_i > 0:
                            bottoms.append(lo_i)
                        trend, ext_i = 1, hi_i
                    else:                   # 先に山、いまは下落中
                        if hi_i > 0:
                            tops.append(hi_i)
                        trend, ext_i = -1, lo_i
            elif trend > 0:
                if fit[i] >= fit[ext_i]:
                    ext_i = i
                elif fit[ext_i] - fit[i] >= thr:
                    tops.append(ext_i)
                    trend, ext_i = -1, i
            else:
                if fit[i] <= fit[ext_i]:
                    ext_i = i
                elif fit[i] - fit[ext_i] >= thr:
                    bottoms.append(ext_i)
                    trend, ext_i = 1, i

        def _mark(idx: list[int], marker: str, mcolor: str, va: str, dy: int) -> None:
            if not idx:
                return
            ax.plot(x[idx], fit[idx], linestyle="none", marker=marker, markersize=8,
                    markerfacecolor=mcolor, markeredgecolor="#000000",
                    markeredgewidth=0.8, zorder=2.8)
            for i in idx:
                ax.annotate(
                    f"{fit[i] * scale[i]:+.2f}{unit}", xy=(x[i], fit[i]), xytext=(0, dy),
                    textcoords="offset points", ha="center", va=va,
                    color=mcolor, fontsize=8, fontweight="bold", zorder=4,
                    bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1),
                )

        _mark(tops, "v", "#ff6060", "bottom", 7)
        _mark(bottoms, "^", "#00ff80", "top", -7)

        all_values.extend(fit.tolist())
        return len(tops), len(bottoms)

    def _draw_iv_hist_futures(
        self, ax_fut, candles: dict, index: dict[datetime, int]
    ) -> None:
        """先物の15分足。どの足も実体の中心（(始値+終値)/2）を 0 の水平線に
        そろえて描く。値段の水準は消え、各足の値幅・向き・実体の大きさだけを
        並べて比べられる。色はエントリー判定と同じ（陽線は赤の塗り、陰線は
        水色の白抜き）。"""
        up_color: str = "#ff4b4b"
        down_color: str = "#4bffff"
        body_w: float = 0.62
        wick_segs: list = []
        wick_colors: list[str] = []
        filled: list = []
        hollow: list = []
        extent: list[float] = []
        for dt, (o, h, low, c) in candles.items():
            i = index.get(dt)
            if i is None:
                continue
            mid: float = (o + c) / 2
            o, h, low, c = o - mid, h - mid, low - mid, c - mid
            up: bool = c >= o
            color: str = up_color if up else down_color
            top: float = max(o, c)
            bottom: float = min(o, c)
            if h > top:
                wick_segs.append([(i, top), (i, h)])
                wick_colors.append(color)
            if bottom > low:
                wick_segs.append([(i, low), (i, bottom)])
                wick_colors.append(color)
            top = bottom + max(top - bottom, 0.5)     # 同値の足も細い線で見せる
            verts = [(i - body_w / 2, bottom), (i + body_w / 2, bottom),
                     (i + body_w / 2, top), (i - body_w / 2, top)]
            (filled if up else hollow).append(verts)
            extent.extend((h, low))

        if wick_segs:
            ax_fut.add_collection(LineCollection(
                wick_segs, colors=wick_colors, linewidths=1.0, zorder=2.2
            ))
        if filled:
            ax_fut.add_collection(PolyCollection(
                filled, facecolors=up_color, edgecolors=up_color,
                linewidths=1.0, zorder=2.2
            ))
        if hollow:
            ax_fut.add_collection(PolyCollection(
                hollow, facecolors="#000000", edgecolors=down_color,
                linewidths=1.0, zorder=2.2
            ))
        # 0 の線（＝どの足も実体の中心がここ）
        ax_fut.axhline(0, color="#aaaaaa", linewidth=1.0, linestyle="-", zorder=2.0)

        span: float = max((abs(v) for v in extent), default=10.0) or 10.0
        ax_fut.set_ylim(-span * 1.1, span * 1.1)
        ax_fut.text(
            0.995, 0.97, "先物15分足（実体の中心を0）",
            transform=ax_fut.transAxes, ha="right", va="top",
            color="#aaaaaa", fontsize=8, zorder=4,
        )
        ax_fut.tick_params(labelsize=8)
        ax_fut.grid(True, axis="y", alpha=0.12)
        ax_fut.set_axisbelow(True)
        for spine in ("top", "left"):
            ax_fut.spines[spine].set_visible(False)
        if not candles:
            ax_fut.text(0.5, 0.5, "先物の分足がありません", transform=ax_fut.transAxes,
                        ha="center", va="center", color="#888888", fontsize=10)

    @staticmethod
    def _iv_hist_up_mask(
        series: list[dict], index: dict, count: int, n: int
    ) -> list[bool]:
        """各時刻で、すべての系列が n 点前より上がっているか。

        系列ごとに点の無い時刻は前後の点から直線で埋める（行使価格によっては
        15分足が飛び飛びで、埋めないと上向きの区間が途切れるため）。系列が
        まだ始まっていない／もう終わった時刻はその系列を判定に入れない。
        判定に入る系列が1本も無い時刻は False。
        """
        filled: list[np.ndarray] = []
        for s in series:
            xs = np.array([index[dt] for dt, _d, _v in s["points"]], dtype=float)
            ys = np.array([d for _dt, d, _v in s["points"]], dtype=float)
            row = np.full(count, np.nan)
            lo, hi = int(xs.min()), int(xs.max())
            grid = np.arange(lo, hi + 1, dtype=float)
            row[lo:hi + 1] = np.interp(grid, xs, ys)
            filled.append(row)

        up: list[bool] = [False] * count
        for i in range(n, count):
            judged: int = 0
            ok: bool = True
            for row in filled:
                now_v, prev_v = row[i], row[i - n]
                if np.isnan(now_v) or np.isnan(prev_v):
                    continue
                judged += 1
                if not now_v > prev_v:
                    ok = False
                    break
            up[i] = ok and judged > 0
        return up

    def _iv_hist_time_text(self, dt: datetime) -> str:
        """カーソルの時刻。横軸の時刻は足の終わりなので、15分足は「始まり–終わり」
        で出す（エントリー判定の時刻は足の始まり。並べて見比べられるように）。
        形成中の足の終わりは今の時刻。足の無い時刻（建時刻など）はその時刻だけ。"""
        if dt not in self._iv_hist_candles:
            return dt.strftime("%m/%d %H:%M")
        bar_start: datetime = dt.replace(
            minute=dt.minute - dt.minute % 15, second=0, microsecond=0
        )
        forming: bool = bar_start != dt
        if not forming:
            bar_start -= timedelta(minutes=15)
        text: str = f"{bar_start.strftime('%m/%d %H:%M')}–{dt.strftime('%H:%M')}"
        return f"{text}（形成中）" if forming else text

    def _set_iv_hist_label(self, ix: int) -> None:
        """ix 番目の時刻の各系列の値（建IV比 と IV）を上のラベルに出す。"""
        if not self._iv_hist_times:
            return
        dt: datetime = self._iv_hist_times[ix]
        parts: list[str] = [self._iv_hist_time_text(dt)]
        if self._iv_hist_up and ix < len(self._iv_hist_up):
            parts.append(
                "<b style='color:#00ff80'>▲全上向き</b>" if self._iv_hist_up[ix]
                else "<span style='color:#888888'>―</span>"
            )
        for s in self._iv_hist_series:
            # その時刻以前で一番新しい点
            value = None
            for p_dt, d, iv in s["points"]:
                if p_dt > dt:
                    break
                value = (d, iv)
            if value is None:
                continue
            parts.append(
                f"<span style='color:{s.get('color', '#ffffff')}'>"
                f"{s['label']}: {value[0]:+.2f} "
                f"（{'VI' if s.get('is_vi') else 'IV'} {value[1]:.2f}%）</span>"
            )
        sigma = self._iv_hist_fut_sigma.get(dt)
        if sigma:
            parts.append(
                f"<span style='color:#ffff00'>先物σ {sigma[1]:+.2f}"
                f"（前日比 {sigma[0]:+.2f}%）</span>"
            )
        candle = self._iv_hist_candles.get(dt)
        if candle:
            o, h, low, c = candle
            color: str = "#ff4b4b" if c >= o else "#4bffff"
            parts.append(
                f"<span style='color:{color}'>先物 始{o:,.0f} 高{h:,.0f} 安{low:,.0f} "
                f"終{c:,.0f}（{c - o:+,.0f} / 幅{h - low:,.0f}）</span>"
            )
        self.iv_hist_label.setText("　".join(parts))

    def _iv_hist_nearest_index(self, dt: datetime) -> int:
        """dt に一番近い時刻の番号（描き直しで横軸の並びが変わっても追える）。"""
        times: list[datetime] = self._iv_hist_times
        ix: int = bisect.bisect_left(times, dt)
        if ix >= len(times):
            return len(times) - 1
        if ix > 0 and dt - times[ix - 1] <= times[ix] - dt:
            return ix - 1
        return ix

    def _show_iv_hist_cursor(self, ix: int) -> None:
        """縦線を ix 番目に置き、その時刻の値をラベルに出す。"""
        for line in self._iv_hist_vline:
            line.set_xdata([ix, ix])
            line.set_visible(True)
        self._set_iv_hist_label(ix)

    def _clear_iv_hist_cursor(self) -> None:
        """縦線を消し、ラベルを最新の値に戻す。"""
        self._iv_hist_cursor_timer.stop()
        self._iv_hist_cursor_dt = None
        if not self._iv_hist_times:
            return
        for line in self._iv_hist_vline:
            line.set_visible(False)
        self._set_iv_hist_label(len(self._iv_hist_times) - 1)
        self.iv_hist_canvas.draw_idle()

    def _on_iv_hist_mouse_move(self, event) -> None:
        if not self._iv_hist_times or not self._iv_hist_vline:
            return
        if not event.inaxes or event.xdata is None:
            self._clear_iv_hist_cursor()
            return
        ix: int = min(max(int(round(event.xdata)), 0), len(self._iv_hist_times) - 1)
        self._iv_hist_cursor_dt = self._iv_hist_times[ix]
        self._iv_hist_cursor_timer.start()      # 動くたびに数え直す
        self._show_iv_hist_cursor(ix)
        self.iv_hist_canvas.draw_idle()

    def _resync_sim_instruments(self) -> None:
        """各行の OptionData / UnderlyingData を、今エンジンにある実体に繋ぎ直す。

        銘柄が kabus の窓を出入りすると OptionMaster 側で作り直されるため、
        建玉を追加したときに掴んだ実体は、いずれ更新が来なくなる。vt_symbol
        から引き直せば、作り直されたあとも最新を見続けられる。

        エンジンに無い銘柄（窓から外れたまま戻っていない）は掴んだままに
        する。最後に見えていた値を残すためで、これは今までの挙動と同じ。
        """
        for pos in self.sim_positions:
            vt_symbol: str = pos.get("vt_symbol", "")
            if not vt_symbol:
                continue
            instrument = self.option_engine.get_instrument(vt_symbol)
            if instrument is None:
                continue
            if pos["kind"] == "futures":
                if isinstance(instrument, UnderlyingData):
                    pos["underlying_data"] = instrument
            elif isinstance(instrument, OptionData):
                pos["option_data"] = instrument

    def _get_sim_positions(self) -> list[dict]:
        """Return enabled simulation positions with live data.
        Closed positions are excluded from greek analysis (delta/gamma/theta/vega)."""
        self._resync_sim_instruments()
        return [
            p for p in self.sim_positions
            if p.get("enabled", True) and not p.get("closed", False)
        ]

    def _get_pricing_model(self):
        """Get the pricing model from the portfolio."""
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        return portfolio.pricing_model

    def _calculate_sim_pnl_at_price(
        self,
        positions: list[dict],
        sim_price: float,
        ref_price: float,
        time_change: float,
        iv_per_1000: float,
    ) -> tuple[float, float, float, float, dict[int, float]]:
        """Calculate P&L for simulation positions using live OptionData."""
        iv_adj: float = iv_per_1000 / 100.0 * ((sim_price - ref_price) / 1000.0)
        pricing_model = self._get_pricing_model()

        total_now: float = 0.0
        total_day_same: float = 0.0
        total_day_adj: float = 0.0
        total_expiry: float = 0.0
        leg_pnls: dict[int, float] = {}

        for i, pos in enumerate(positions):
            lots: int = pos["lots"]
            size: int = pos["size"]
            entry_price: float = pos.get("entry_price", 0)

            if pos["kind"] == "futures":
                fm: float = pos.get("futures_multiplier", 1.0)
                # PnL based on entry price (建値)
                pnl: float = (sim_price - entry_price) * lots * size * fm
                total_now += pnl
                total_day_same += pnl
                total_day_adj += pnl
                total_expiry += pnl
                leg_pnls[i] = pnl
            else:
                opt: OptionData | None = pos.get("option_data")
                if not opt or not opt.mid_impv:
                    continue

                cp: int = opt.option_type
                strike: float = opt.strike_price
                iv: float = opt.mid_impv
                rate: float = opt.interest_rate
                tte: float = opt.time_to_expiry
                adj: float = opt.underlying_adjustment
                new_underlying: float = sim_price + adj

                # Baseline: entry price (建値) at time of position entry
                base: float = entry_price

                # Scenario 1: current time, current IV
                p_now: float = pricing_model.calculate_price(
                    new_underlying, strike, rate, tte, iv, cp
                )
                total_now += (p_now - base) * lots * size

                # Scenario 2: +N days, same IV
                new_t: float = max(tte - time_change, 1e-6)
                p_day: float = pricing_model.calculate_price(
                    new_underlying, strike, rate, new_t, iv, cp
                )
                total_day_same += (p_day - base) * lots * size

                # Scenario 3: +N days, IV adjusted
                new_iv: float = max(iv + iv_adj, 0.01)
                p_adj: float = pricing_model.calculate_price(
                    new_underlying, strike, rate, new_t, new_iv, cp
                )
                total_day_adj += (p_adj - base) * lots * size

                # Scenario 4: expiration
                intrinsic: float = max(0.0, cp * (new_underlying - strike))
                total_expiry += (intrinsic - base) * lots * size

                leg_pnls[i] = (p_adj - base) * lots * size

        return total_now, total_day_same, total_day_adj, total_expiry, leg_pnls

    def _calculate_pnl_at_price(
        self,
        portfolio: PortfolioData,
        sim_price: float,
        ref_price: float,
        time_change: float,
        iv_per_1000: float,
    ) -> tuple[float, float, float, float, dict[str, float]]:
        """Calculate portfolio P&L at a simulated underlying price.

        Returns (pnl_now, pnl_day_same_iv, pnl_day_adj_iv, pnl_expiry, leg_pnls)
        in raw yen.
        """
        price_ratio: float = sim_price / ref_price
        iv_adj: float = iv_per_1000 / 100.0 * ((sim_price - ref_price) / 1000.0)

        total_now: float = 0.0
        total_day_same: float = 0.0
        total_day_adj: float = 0.0
        total_expiry: float = 0.0
        leg_pnls: dict[str, float] = {}

        # Underlying (futures) P&L — same for all time scenarios
        for underlying in portfolio.underlyings.values():
            if not underlying.net_pos:
                continue
            pnl: float = (underlying.mid_price * price_ratio - underlying.mid_price) \
                * underlying.net_pos * underlying.size
            total_now += pnl
            total_day_same += pnl
            total_day_adj += pnl
            total_expiry += pnl
            leg_pnls[underlying.vt_symbol] = pnl

        # Option P&L
        for option in portfolio.options.values():
            if not option.net_pos or not option.mid_impv or not option.tick:
                continue

            current_last: float = option.tick.last_price
            if not current_last:
                continue

            new_underlying: float = option.underlying.mid_price * price_ratio + option.underlying_adjustment
            multiplier: float = option.net_pos * option.size

            # Scenario 1: current time, current IV
            try:
                p_now, _, _, _, _ = option.calculate_greeks(
                    new_underlying, option.strike_price, option.interest_rate,
                    option.time_to_expiry, option.mid_impv, option.option_type
                )
            except Exception:
                p_now = current_last
            total_now += (p_now - current_last) * multiplier

            # Scenario 2: +N days, same IV
            new_t: float = max(option.time_to_expiry - time_change, 1e-6)
            try:
                p_day, _, _, _, _ = option.calculate_greeks(
                    new_underlying, option.strike_price, option.interest_rate,
                    new_t, option.mid_impv, option.option_type
                )
            except Exception:
                p_day = current_last
            total_day_same += (p_day - current_last) * multiplier

            # Scenario 3: +N days, IV adjusted by underlying move
            new_iv: float = max(option.mid_impv + iv_adj, 0.01)
            try:
                p_adj, _, _, _, _ = option.calculate_greeks(
                    new_underlying, option.strike_price, option.interest_rate,
                    new_t, new_iv, option.option_type
                )
            except Exception:
                p_adj = current_last
            total_day_adj += (p_adj - current_last) * multiplier

            # Scenario 4: at expiration (intrinsic only)
            intrinsic: float = max(
                0.0, option.option_type * (new_underlying - option.strike_price)
            )
            total_expiry += (intrinsic - current_last) * multiplier

            # Leg P&L uses the IV-adjusted scenario
            leg_pnls[option.vt_symbol] = (p_adj - current_last) * multiplier

        return total_now, total_day_same, total_day_adj, total_expiry, leg_pnls

    def run_analysis(self) -> None:
        is_sim: bool = self.mode_combo.currentIndex() == 1

        if is_sim:
            self._run_sim_analysis()
        else:
            self._run_portfolio_analysis()

    # ------------------------------------------------------------------
    #  Portfolio mode
    # ------------------------------------------------------------------
    def _run_portfolio_analysis(self) -> None:
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        # Find reference underlying with valid price
        ref_price: float = 0.0
        for underlying in portfolio.underlyings.values():
            if underlying.mid_price:
                ref_price = underlying.mid_price
                break

        if not ref_price:
            QtWidgets.QMessageBox.warning(
                self, "エラー",
                "原資産の価格データがありません",
                QtWidgets.QMessageBox.Ok
            )
            return

        # Read parameters
        price_range: int = self.price_range_spin.value()
        step_sigma: float = self._step_sigma()
        days: int = self.days_spin.value()
        iv_per_1000: float = self.iv_sensitivity_spin.value()
        time_change: float = days / ANNUAL_DAYS
        show_legs: bool = self.show_legs_check.isChecked()

        # Build leg labels
        leg_labels: dict[str, str] = {}
        if show_legs:
            for underlying in portfolio.underlyings.values():
                if underlying.net_pos:
                    pos_str = f"+{underlying.net_pos}" if underlying.net_pos > 0 \
                        else str(underlying.net_pos)
                    leg_labels[underlying.vt_symbol] = f"先物 {pos_str}枚"
            for option in portfolio.options.values():
                if option.net_pos and option.mid_impv and option.tick:
                    cp_str = "C" if option.option_type > 0 else "P"
                    pos_str = f"+{option.net_pos}" if option.net_pos > 0 \
                        else str(option.net_pos)
                    leg_labels[option.vt_symbol] = \
                        f"{cp_str}{option.strike_price:.0f} {pos_str}枚"

        # Fine-grained prices for smooth chart curves
        fine_step: int = 100
        prices_fine: np.ndarray = np.arange(
            ref_price - price_range,
            ref_price + price_range + fine_step,
            fine_step,
        )

        pnl_now_arr: list[float] = []
        pnl_day_same_arr: list[float] = []
        pnl_day_adj_arr: list[float] = []
        pnl_expiry_arr: list[float] = []
        leg_pnl_arrs: dict[str, list[float]] = {k: [] for k in leg_labels}
        greeks_data: dict[str, dict[str, list[float]]] = {
            k: {"now": [], "day_same": [], "day_adj": []}
            for k in ("delta", "gamma", "theta", "vega")
        }

        for sim_price in prices_fine:
            sp: float = float(sim_price)
            now, day_same, day_adj, expiry, legs = self._calculate_pnl_at_price(
                portfolio, sp, ref_price, time_change, iv_per_1000
            )
            pnl_now_arr.append(now / 1000)
            pnl_day_same_arr.append(day_same / 1000)
            pnl_day_adj_arr.append(day_adj / 1000)
            pnl_expiry_arr.append(expiry / 1000)

            for key in leg_pnl_arrs:
                leg_pnl_arrs[key].append(legs.get(key, 0) / 1000)

            g_now, g_ds, g_da = self._calculate_portfolio_greeks_at_price(
                portfolio, sp, ref_price, time_change, iv_per_1000
            )
            for gk in ("delta", "gamma", "theta", "vega"):
                greeks_data[gk]["now"].append(g_now[gk])
                greeks_data[gk]["day_same"].append(g_ds[gk])
                greeks_data[gk]["day_adj"].append(g_da[gk])

        # Step-level values for the results table (descending price grid)
        price_levels: list[tuple[float, str]] = self._build_price_levels(
            ref_price, None, None, price_range, step_sigma,
        )

        # Base Greeks at ref_price for Taylor decomposition (contributions)
        base_g, _, _ = self._calculate_portfolio_greeks_at_price(
            portfolio, ref_price, ref_price, 0.0, 0.0,
        )

        table_data: list[dict] = []
        for sp, _lbl in price_levels:
            now, day_same, day_adj, expiry, _ = self._calculate_pnl_at_price(
                portfolio, sp, ref_price, time_change, iv_per_1000
            )
            iv_change_pct: float = iv_per_1000 * ((sp - ref_price) / 1000.0)

            # Greek values at sim_price (current time, current IV)
            g_at_p, _, _ = self._calculate_portfolio_greeks_at_price(
                portfolio, sp, ref_price, 0.0, 0.0,
            )

            # Taylor contributions around ref state
            ds: float = sp - ref_price
            delta_contrib: float = base_g["delta"] * ds
            gamma_contrib: float = 0.5 * base_g["gamma"] * ds * ds
            theta_contrib: float = base_g["theta"] * days
            vega_contrib: float = base_g["vega"] * iv_change_pct

            table_data.append({
                "price": sp,
                "iv_change": iv_change_pct,
                "pnl_now": now / 1000,
                "pnl_day_same": day_same / 1000,
                "pnl_day_adj": day_adj / 1000,
                "pnl_expiry": expiry / 1000,
                "delta": g_at_p["delta"] / 1000,
                "gamma": g_at_p["gamma"] / 1000,
                "theta": g_at_p["theta"] / 1000,
                "vega": g_at_p["vega"] / 1000,
                "iv_value": iv_change_pct,
                "delta_contrib": delta_contrib / 1000,
                "gamma_contrib": gamma_contrib / 1000,
                "theta_contrib": theta_contrib / 1000,
                "vega_contrib": vega_contrib / 1000,
            })

        # Portfolio greeks for title
        greeks_str: str = (
            f"Δ:{portfolio.pos_delta:.2f}  Γ:{portfolio.pos_gamma:.2f}  "
            f"Θ:{portfolio.pos_theta:.2f}  V:{portfolio.pos_vega:.2f}"
        )

        self._update_chart(
            prices_fine, pnl_now_arr, pnl_day_same_arr, pnl_day_adj_arr,
            pnl_expiry_arr, leg_pnl_arrs, leg_labels, ref_price, days,
            show_legs, greeks_str,
        )
        self._update_greeks_charts(prices_fine, greeks_data, ref_price, days)
        self._update_table(table_data, days)

    # ------------------------------------------------------------------
    #  Simulation mode
    # ------------------------------------------------------------------
    def _run_sim_analysis(self) -> None:
        positions: list[dict] = self._get_sim_positions()
        if not positions:
            return

        # Determine ref_price from the first position's underlying
        ref_price: float = 0.0
        for pos in positions:
            opt: OptionData | None = pos.get("option_data")
            und: UnderlyingData | None = pos.get("underlying_data")
            if opt and opt.underlying and opt.underlying.mid_price:
                ref_price = opt.underlying.mid_price
                break
            elif und and und.mid_price:
                ref_price = und.mid_price
                break
        if not ref_price:
            return

        price_range: int = self.price_range_spin.value()
        step_sigma: float = self._step_sigma()
        days: int = self.days_spin.value()
        time_change: float = days / ANNUAL_DAYS
        show_legs: bool = self.show_legs_check.isChecked()

        # ATM-IV daily band basis (前日終値 & 日次ATM IV): drives the σ price grid
        # and the interpretation of IV感応度 (%IV per +0.5σ).
        tbl_symbol: str = positions[0]["chain_symbol"]
        tbl_base: float | None = self._load_prev_day_close(tbl_symbol.split(".")[0])
        tbl_chain = self.option_engine.get_portfolio(self.portfolio_name).chains.get(tbl_symbol)
        tbl_div: float | None = (
            tbl_chain.atm_impv / (252 ** 0.5) if tbl_chain and tbl_chain.atm_impv else None
        )

        # IV感応度 input = %IV per +0.5σ futures move → convert to the internal
        # %/1000pt used by the P&L engine.
        iv_sens: float = self.iv_sensitivity_spin.value()
        if tbl_base and tbl_div:
            price_per_half_sigma: float = 0.5 * tbl_div * tbl_base
            iv_per_1000: float = (
                iv_sens * 1000.0 / price_per_half_sigma if price_per_half_sigma else 0.0
            )
        else:
            iv_per_1000 = iv_sens

        # Total fees (千円) for enabled/open positions, subtracted from every P&L
        # curve & table row so they match the sim table's top 合計損益 (net of
        # fees). Split into 手数料 (実費) and 取引手数料 (決済見積り) for display.
        fee_actual_yen: float = 0.0
        trade_fee_yen: float = 0.0
        for pos in positions:
            fee_actual_yen += pos.get("fee", 0.0)
            if pos["kind"] == "futures":
                _und = pos.get("underlying_data")
                _cp: float = (
                    self._snap_price(_und.mid_price, "futures",
                                     pos.get("futures_multiplier", 1.0) < 1.0)
                    if _und and _und.mid_price else pos.get("manual_price", 0.0)
                )
            else:
                _opt = pos.get("option_data")
                _cp = (
                    self._snap_price(_opt.mid_price, "option")
                    if _opt and _opt.mid_price else pos.get("manual_price", 0.0)
                )
            trade_fee_yen += self._estimate_trade_fee_yen(
                pos, _cp if _cp else pos.get("entry_price", 0)
            )
        fee_actual_k: float = fee_actual_yen / 1000.0
        trade_fee_k: float = trade_fee_yen / 1000.0
        total_fee_k: float = fee_actual_k + trade_fee_k

        # Build leg labels from simulation positions
        leg_labels: dict[int, str] = {}
        if show_legs:
            for i, pos in enumerate(positions):
                sign: str = "+" if pos["lots"] > 0 else ""
                if pos["kind"] == "futures":
                    leg_labels[i] = f"{pos['label']} {sign}{pos['lots']}枚"
                else:
                    cp_str = "C" if pos["cp"] == 1 else "P"
                    leg_labels[i] = \
                        f"{cp_str}{pos['strike']:.0f} {sign}{pos['lots']}枚"

        # Fine-grained prices
        fine_step: int = 100
        prices_fine: np.ndarray = np.arange(
            ref_price - price_range,
            ref_price + price_range + fine_step,
            fine_step,
        )

        pnl_now_arr: list[float] = []
        pnl_day_same_arr: list[float] = []
        pnl_day_adj_arr: list[float] = []
        pnl_expiry_arr: list[float] = []
        leg_pnl_arrs: dict[int, list[float]] = {k: [] for k in leg_labels}
        greeks_data: dict[str, dict[str, list[float]]] = {
            k: {"now": [], "day_same": [], "day_adj": []}
            for k in ("delta", "gamma", "theta", "vega")
        }

        for sim_price in prices_fine:
            sp: float = float(sim_price)
            now, day_same, day_adj, expiry, legs = self._calculate_sim_pnl_at_price(
                positions, sp, ref_price, time_change, iv_per_1000,
            )
            pnl_now_arr.append(now - total_fee_k)
            pnl_day_same_arr.append(day_same - total_fee_k)
            pnl_day_adj_arr.append(day_adj - total_fee_k)
            pnl_expiry_arr.append(expiry - total_fee_k)

            for key in leg_pnl_arrs:
                leg_pnl_arrs[key].append(legs.get(key, 0))

            g_now, g_ds, g_da = self._calculate_sim_greeks_at_price(
                positions, sp, ref_price, time_change, iv_per_1000,
            )
            for gk in ("delta", "gamma", "theta", "vega"):
                greeks_data[gk]["now"].append(g_now[gk])
                greeks_data[gk]["day_same"].append(g_ds[gk])
                greeks_data[gk]["day_adj"].append(g_da[gk])

        # Result-table price rows: σ grid anchored at 前日終値, within
        # [ref ± 価格範囲], stepped by ステップ(σ), descending, incl. 現在/前終.
        price_levels: list[tuple[float, str]] = self._build_price_levels(
            ref_price, tbl_base, tbl_div, price_range, step_sigma,
        )

        # Base Greeks at ref_price for Taylor decomposition (contributions)
        base_g, _, _ = self._calculate_sim_greeks_at_price(
            positions, ref_price, ref_price, 0.0, 0.0,
        )

        # Entry PnL (建値差金): gain/loss from entry prices at current underlying
        entry_pnl, _, _, _, _ = self._calculate_sim_pnl_at_price(
            positions, ref_price, ref_price, 0.0, 0.0,
        )

        table_data: list[dict] = []
        for sp, iv_level in price_levels:
            now, day_same, day_adj, expiry, _ = self._calculate_sim_pnl_at_price(
                positions, sp, ref_price, time_change, iv_per_1000,
            )
            iv_change_pct: float = iv_per_1000 * ((sp - ref_price) / 1000.0)

            # Greek values at sim_price (current time, current IV)
            g_at_p, _, _ = self._calculate_sim_greeks_at_price(
                positions, sp, ref_price, 0.0, 0.0,
            )

            # Taylor contributions around ref state
            ds: float = sp - ref_price
            delta_contrib: float = base_g["delta"] * ds
            gamma_contrib: float = 0.5 * base_g["gamma"] * ds * ds
            theta_contrib: float = base_g["theta"] * days
            vega_contrib: float = base_g["vega"] * iv_change_pct

            table_data.append({
                "price": sp,
                "iv_level": iv_level,
                "fut_diff": sp - ref_price,
                "iv_change": iv_change_pct,
                "pnl_now": now - total_fee_k,
                "pnl_day_same": day_same - total_fee_k,
                "pnl_day_adj": day_adj - total_fee_k,
                "pnl_expiry": expiry - total_fee_k,
                "fee_actual": fee_actual_k,
                "fee_trade": trade_fee_k,
                "delta": g_at_p["delta"],
                "gamma": g_at_p["gamma"],
                "theta": g_at_p["theta"],
                "vega": g_at_p["vega"],
                "iv_value": iv_change_pct,
                "entry_pnl": entry_pnl,
                "delta_contrib": delta_contrib,
                "gamma_contrib": gamma_contrib,
                "theta_contrib": theta_contrib,
                "vega_contrib": vega_contrib,
            })

        # Greeks summary for simulation
        greeks_str = self._calc_sim_greeks_str(positions, ref_price)

        # Collect checked (enabled) futures entry prices for vertical markers
        futures_entries: list[tuple[float, int]] = []
        for pos in positions:
            if pos["kind"] == "futures" and pos.get("entry_price"):
                futures_entries.append((pos["entry_price"], pos["lots"]))

        # Current-value label figures (positions are already enabled & open):
        #   現在損益 = Σ (current price − entry price)×lots×size, using each
        #             leg's ACTUAL current mid price so it matches the table's
        #             合計損益 and is correct per-month (the payoff curve reprices
        #             every leg on a single underlying axis, which drifts for a
        #             second month, so we don't interpolate it here).
        #   先物差   = current futures price − entry price (futures legs only)
        #   IV差     = Σ per-leg IV差分 (matching the sim table's IV差分 column)
        sum_fut_diff: float = 0.0
        sum_iv_diff: float = 0.0
        current_total_pnl: float = 0.0
        sum_fee: float = 0.0
        sum_trade_fee: float = 0.0
        for pos in positions:
            lots: int = pos["lots"]
            size: int = pos["size"]
            entry_price: float = pos.get("entry_price", 0) or 0
            sum_fee += pos.get("fee", 0.0)          # 手数料 + 税金 (cost)
            # Fall back to the hand-input 現在値 (manual_price) when no live
            # price (e.g. out of NK225_OP_STRIKE_SCOPE → no updates).
            manual_price: float = pos.get("manual_price", 0.0) or 0.0
            if pos["kind"] == "futures":
                fm: float = pos.get("futures_multiplier", 1.0)
                und = pos.get("underlying_data")
                cur_price: float = (
                    self._snap_price(und.mid_price, "futures", fm < 1.0)
                    if und and und.mid_price else manual_price
                )
                if cur_price:
                    current_total_pnl += (cur_price - entry_price) * lots * size * fm
                    if entry_price:
                        sum_fut_diff += cur_price - entry_price
                sum_trade_fee += self._estimate_trade_fee_yen(
                    pos, cur_price if cur_price else entry_price)
            else:
                opt = pos.get("option_data")
                cur_opt_price: float = (
                    self._snap_price(opt.mid_price, "option")
                    if opt and opt.mid_price else manual_price
                )
                if cur_opt_price:
                    current_total_pnl += (cur_opt_price - entry_price) * lots * size
                sum_trade_fee += self._estimate_trade_fee_yen(
                    pos, cur_opt_price if cur_opt_price else entry_price)
                entry_iv: float = pos.get("entry_iv", 0) or 0
                cur_iv: float = (opt.mid_impv or 0) if opt else 0
                if cur_iv and entry_iv:
                    sum_iv_diff += (cur_iv - entry_iv) * 100

        # Subtract commission + tax and the estimated close fee so 現在損益
        # matches the table's 合計損益. Fees are in yen, P&L in 千円 → /1000.
        current_total_pnl -= sum_fee / 1000.0
        current_total_pnl -= sum_trade_fee / 1000.0

        # Make the 現在 row's 現在P&L exactly equal the sim table's 合計損益 /
        # 現在損益 label: use the live snapped-mid figure (current_total_pnl)
        # instead of the model reprice at ref (which differs by the futures
        # snapping and model-vs-mid).
        for _tr in table_data:
            if _tr.get("iv_level") == "現在":
                _tr["pnl_now"] = current_total_pnl
                break

        # Base price (prev-day futures close) + ATM daily IV for vertical bands,
        # taken from the reference (first) position's chain.
        base_price: float | None = None
        daily_iv: float | None = None
        ref_chain_symbol: str = positions[0]["chain_symbol"]
        base_price = self._load_prev_day_close(ref_chain_symbol.split(".")[0])
        portfolio_data: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        ref_chain: ChainData | None = portfolio_data.chains.get(ref_chain_symbol)
        if ref_chain and ref_chain.atm_impv:
            daily_iv = ref_chain.atm_impv / (252 ** 0.5)

        self._update_chart(
            prices_fine, pnl_now_arr, pnl_day_same_arr, pnl_day_adj_arr,
            pnl_expiry_arr, leg_pnl_arrs, leg_labels, ref_price, days,
            show_legs, greeks_str, futures_entries=futures_entries,
            fut_diff=sum_fut_diff, iv_diff=sum_iv_diff,
            current_pnl_value=current_total_pnl,
            base_price=base_price, daily_iv=daily_iv,
        )
        self._update_greeks_charts(
            prices_fine, greeks_data, ref_price, days,
            is_sim=True, futures_entries=futures_entries,
            fut_diff=sum_fut_diff, iv_diff=sum_iv_diff,
            base_price=base_price, daily_iv=daily_iv,
        )
        self._update_table(table_data, days, is_sim=True)

    def _load_prev_day_close(self, futures_symbol: str) -> float | None:
        """Previous day's futures close (pre_close of the latest minute bar)."""
        now: datetime = datetime.now(DB_TZ)
        start: datetime = now - timedelta(days=2)
        database: BaseDatabase = get_database()
        bars: list[BarData] = database.load_bar_data(
            symbol=futures_symbol,
            exchange=Exchange.JPX,
            interval=Interval.MINUTE,
            start=start,
            end=now,
        )
        if not bars:
            return None
        pre_close: float = bars[-1].pre_close
        return pre_close if pre_close else None

    def _load_futures_daily_close_series(
        self, futures_symbol: str, days: int
    ) -> dict[str, float]:
        """Daily futures close per session date (night session 17:00+ → next day)."""
        now: datetime = datetime.now(DB_TZ)
        start: datetime = now - timedelta(days=days)
        database: BaseDatabase = get_database()
        bars: list[BarData] = database.load_bar_data(
            symbol=futures_symbol, exchange=Exchange.JPX,
            interval=Interval.MINUTE, start=start, end=now,
        )
        close_by_date: dict[str, float] = {}
        for bar in bars:
            session_dt = bar.datetime + timedelta(days=1) if bar.datetime.hour >= 17 else bar.datetime
            close_by_date[session_dt.strftime("%Y-%m-%d")] = bar.close_price
        return close_by_date

    def _estimate_iv_per_1000(self, chain_symbol: str, days: int) -> float | None:
        """Spot-vol beta: regress daily ΔATM_IV(%) on Δfutures, scaled per 1000pt.

        Returns %-IV change per 1000 futures points (negative for the usual
        equity-index leverage effect), or None if there isn't enough data.
        """
        month: str = chain_symbol.split(".")[0].split("-")[1]

        # ATM IV (Δ0.5) per session date, in annualized % points.
        all_bars: list[BarData] = _load_option_bars_with_today(days)
        month_bars: list[BarData] = _filter_bars_by_month(all_bars, month)
        date_bars: dict[str, list[BarData]] = {}
        for bar in month_bars:
            if bar.iv <= 0 or bar.delta == 0:
                continue
            date_bars.setdefault(bar.datetime.strftime("%Y-%m-%d"), []).append(bar)
        atm_iv_by_date: dict[str, float] = {}
        for date_key, day_bars in date_bars.items():
            iv: float | None = _interpolate_iv_at_delta(day_bars, -0.5)
            if iv and iv > 0:
                atm_iv_by_date[date_key] = iv * 100.0

        # Futures close per session date.
        fut_close: dict[str, float] = self._load_futures_daily_close_series(
            chain_symbol.split(".")[0], days
        )

        dates: list[str] = sorted(set(atm_iv_by_date) & set(fut_close))
        if len(dates) < 3:
            return None

        # Least-squares slope through the origin over daily changes.
        sxx: float = 0.0
        sxy: float = 0.0
        for k in range(1, len(dates)):
            d_s: float = fut_close[dates[k]] - fut_close[dates[k - 1]]
            d_iv: float = atm_iv_by_date[dates[k]] - atm_iv_by_date[dates[k - 1]]
            sxx += d_s * d_s
            sxy += d_s * d_iv
        if sxx <= 0:
            return None
        return (sxy / sxx) * 1000.0

    def _estimate_iv_per_half_sigma(
        self, chain_symbol: str, days: int, delta_type: str,
        base: float | None, daily_iv: float | None,
    ) -> float | None:
        """Regress intraday IV level(%) on futures price level over the last N
        days for the chosen delta type, and return %IV change per +0.5σ move.

        Uses the ATM / eris Δ0.1 IV recorded on the futures minute bars — the
        same series as 株価チャット's iv_item. delta_type ∈
        {Put Δ0.10, ATM (Δ0.50), Call Δ0.10, 全デルタ}.
        """
        symbol: str = chain_symbol.split(".")[0]     # e.g. nk-2609
        now: datetime = datetime.now(DB_TZ)
        start: datetime = now - timedelta(days=days)
        bars: list[BarData] = get_database().load_bar_data(
            symbol=symbol, exchange=Exchange.JPX,
            interval=Interval.MINUTE, start=start, end=now,
        )
        if not bars:
            return None

        fields_map: dict[str, list[str]] = {
            "Put Δ0.10": ["eris_p_iv"],
            "ATM (Δ0.50)": ["atm_iv"],
            "Call Δ0.10": ["eris_c_iv"],
            "全デルタ": ["eris_p_iv", "atm_iv", "eris_c_iv"],
        }
        fields: list[str] = fields_map.get(delta_type, ["atm_iv"])

        # OLS regression of IV LEVEL(%) on futures price LEVEL over the window —
        # this captures the overall IV↔price co-movement you read off the chart
        # (steeper than tiny per-minute deltas, which are dominated by noise and
        # dilute the slope toward zero). For 全デルタ, average the per-series
        # slopes (put/atm/call sit at different IV levels, so don't pool them).
        slopes: list[float] = []
        for field in fields:
            pts: list[tuple[float, float]] = []
            for bar in bars:
                iv = getattr(bar, field, 0) or 0
                price = bar.close_price
                if iv > 0 and price:
                    pts.append((price, iv * 100.0))
            if len(pts) < 10:
                continue
            n: int = len(pts)
            mx: float = sum(p for p, _ in pts) / n
            my: float = sum(v for _, v in pts) / n
            sxx: float = sum((p - mx) ** 2 for p, _ in pts)
            sxy: float = sum((p - mx) * (v - my) for p, v in pts)
            if sxx > 0:
                slopes.append(sxy / sxx)             # %IV per futures point
        if not slopes:
            return None
        slope_per_point: float = sum(slopes) / len(slopes)
        if base and daily_iv:
            return slope_per_point * (0.5 * daily_iv * base)   # per +0.5σ
        return slope_per_point * 1000.0              # fallback (per 1000pt)

    def _auto_iv_sensitivity(self) -> None:
        """Estimate IV感応度 (%IV/+0.5σ) from recent intraday IV, for the chosen
        参照日数 and Δ種別, and fill the spinbox."""
        positions: list[dict] = self.sim_positions
        chain_symbol: str = ""
        if positions:
            chain_symbol = positions[0]["chain_symbol"]
        else:
            chain_symbol = self.sim_month_combo.currentData() or ""
        if not chain_symbol:
            QtWidgets.QMessageBox.warning(
                self, "自動計算", "対象の限月がありません（ポジションを追加してください）",
                QtWidgets.QMessageBox.Ok,
            )
            return

        days: int = self.iv_auto_days_spin.value()
        delta_type: str = self.iv_auto_delta_combo.currentText()
        base = self._load_prev_day_close(chain_symbol.split(".")[0])
        chain = self.option_engine.get_portfolio(self.portfolio_name).chains.get(chain_symbol)
        div = chain.atm_impv / (252 ** 0.5) if chain and chain.atm_impv else None

        est: float | None = self._estimate_iv_per_half_sigma(
            chain_symbol, days, delta_type, base, div
        )
        if est is None:
            QtWidgets.QMessageBox.warning(
                self, "自動計算",
                "IV感応度を推定できるデータが不足しています。\n"
                "（先物分足のIV記録が参照日数内に十分あるか確認してください）",
                QtWidgets.QMessageBox.Ok,
            )
            return

        # Clamp into the spinbox range and apply.
        lo: float = self.iv_sensitivity_spin.minimum()
        hi: float = self.iv_sensitivity_spin.maximum()
        self.iv_sensitivity_spin.setValue(max(lo, min(hi, est)))
        self._run_sim_analysis()

    def _reset_iv_sensitivity(self) -> None:
        """Set IV感応度 to a simple baseline: the 0.5σ ATM IV変動値 / +0.5σ,
        i.e. 0.5 × 現在の日次ATM IV(%) = 0.5 × (現在ATM IV年率 ÷ √252) × 100.
        This equals 株価チャット iv_item's ATM 0.5σ band (≈0.9%/+0.5σ)."""
        positions: list[dict] = self.sim_positions
        chain_symbol: str = (
            positions[0]["chain_symbol"] if positions
            else (self.sim_month_combo.currentData() or "")
        )
        chain = (
            self.option_engine.get_portfolio(self.portfolio_name).chains.get(chain_symbol)
            if chain_symbol else None
        )
        if not chain or not chain.atm_impv:
            QtWidgets.QMessageBox.warning(
                self, "ATM既定", "現在のATM IVが取得できません（限月・データを確認してください）",
                QtWidgets.QMessageBox.Ok,
            )
            return
        # 0.5σ ATM IV変動値 = 0.5 × 日次ATM IV(%) = 0.5 × (年率ATM IV ÷ √252) × 100.
        # Matches 株価チャット iv_item's ATM 0.5σ band.
        value: float = chain.atm_impv / (252 ** 0.5) * 100.0 * 0.5
        lo: float = self.iv_sensitivity_spin.minimum()
        hi: float = self.iv_sensitivity_spin.maximum()
        self.iv_sensitivity_spin.setValue(max(lo, min(hi, value)))
        self._run_sim_analysis()

    @staticmethod
    def _draw_sigma_x_tags(ax, prices, tags: list[tuple[float, str]]) -> None:
        """前日終値・σ縦線の値段を、X軸の目盛りの数字の下の行（元のX軸名の
        位置）に札で出す。点数図の札と同じ見た目（地は暗い色、字は線の色）。
        描いている価格の範囲の外の線は出さない。"""
        if not len(prices):
            return
        x_min, x_max = float(prices[0]), float(prices[-1])
        for tag_x, tag_color in tags:
            if not (x_min <= tag_x <= x_max):
                continue
            ax.annotate(
                f"{tag_x:,.0f}",
                xy=(tag_x, 0.0), xycoords=ax.get_xaxis_transform(),
                xytext=(0, -19), textcoords="offset points",
                ha="center", va="top", color=tag_color, fontsize=8,
                bbox=dict(boxstyle="square,pad=0.2", fc="#101418", ec="none"),
                annotation_clip=False, zorder=6,
            )

    @staticmethod
    def _find_upside_breakeven(
        prices, pnl: list[float], current_price: float
    ) -> float | None:
        """First price above current_price where P&L crosses loss→profit.

        Scans the curve upward from the current price and returns the
        interpolated price of the first negative→positive zero crossing, or
        None if there is none (already profitable upward, or loss everywhere).
        """
        n: int = min(len(prices), len(pnl))
        for i in range(1, n):
            if float(prices[i]) <= current_price:
                continue
            y0: float = pnl[i - 1]
            y1: float = pnl[i]
            if y0 < 0 <= y1:  # loss → profit
                x0: float = float(prices[i - 1])
                x1: float = float(prices[i])
                if y1 == y0:
                    return x1
                return x0 + (0.0 - y0) / (y1 - y0) * (x1 - x0)
        return None

    def _calc_sim_greeks_str(
        self,
        positions: list[dict],
        ref_price: float,
    ) -> str:
        """Calculate aggregate greeks for simulation positions using live data."""
        total_delta: float = 0.0
        total_gamma: float = 0.0
        total_theta: float = 0.0
        total_vega: float = 0.0

        for pos in positions:
            lots: int = pos["lots"]
            size: int = pos["size"]
            if pos["kind"] == "futures":
                fm: float = pos.get("futures_multiplier", 1.0)
                total_delta += lots * size * fm
            else:
                opt: OptionData | None = pos.get("option_data")
                if not opt or not opt.mid_impv:
                    continue
                # Use same greeks as T型报价
                total_delta += opt.theo_delta * lots
                total_gamma += opt.theo_gamma * lots
                total_theta += opt.theo_theta * lots
                total_vega += opt.theo_vega * lots

        return (
            f"Δ:{total_delta:.2f}  Γ:{total_gamma:.6f}  "
            f"Θ:{total_theta:.2f}  V:{total_vega:.2f}"
        )

    # ------------------------------------------------------------------
    #  Chart rendering
    # ------------------------------------------------------------------
    def _update_chart(
        self,
        prices: np.ndarray,
        pnl_now: list[float],
        pnl_day_same: list[float],
        pnl_day_adj: list[float],
        pnl_expiry: list[float],
        leg_pnl_arrs: dict,
        leg_labels: dict,
        current_price: float,
        days: int,
        show_legs: bool,
        greeks_str: str = "",
        futures_entries: list[tuple[float, int]] | None = None,
        fut_diff: float | None = None,
        iv_diff: float | None = None,
        current_pnl_value: float | None = None,
        base_price: float | None = None,
        daily_iv: float | None = None,
    ) -> None:
        self.pnl_ax.clear()

        # Individual position legs (thin, semi-transparent)
        if show_legs and leg_pnl_arrs:
            leg_colors = [
                "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
                "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9",
            ]
            for i, (key, pnls) in enumerate(leg_pnl_arrs.items()):
                color = leg_colors[i % len(leg_colors)]
                label = leg_labels.get(key, str(key))
                self.pnl_ax.plot(
                    prices, pnls, color=color, linewidth=1, alpha=0.6, label=label,
                )

        # Main scenario curves
        self.pnl_ax.plot(prices, pnl_now, color="white", linewidth=2.5, label="現在")
        self.pnl_ax.plot(
            prices, pnl_day_same, color="#00BFFF", linewidth=2,
            label=f"+{days}日(同IV)",
        )
        self.pnl_ax.plot(
            prices, pnl_day_adj, color="#FFD700", linewidth=2,
            label=f"+{days}日(IV変動)",
        )
        if self.show_expiry_check.isChecked():
            self.pnl_ax.plot(
                prices, pnl_expiry, color="#808080", linewidth=1,
                linestyle="--", label="満期",
            )

        # Reference lines
        self.pnl_ax.axvline(
            x=current_price, color="#00FFFF", linestyle=":", alpha=0.9, linewidth=2.2,
            label=f"現在値: {current_price:.0f}",
        )
        self.pnl_ax.axhline(y=0, color="#00E676", linestyle="-", alpha=0.6)

        # Base price (previous day's futures close) + ATM IV daily bands,
        # drawn as vertical lines like vnpy.chart.item.CandleItem._draw_bar_picture:
        # base_price × (1 ± daily_iv × mult) for mult 0.5/1.0/1.5/2.0.
        if base_price:
            self.pnl_ax.axvline(
                x=base_price, color="#FFD700", linestyle=":", alpha=0.9,
                linewidth=2.2, label=f"前日終値: {base_price:.0f}",
            )
            # 線の値段をX軸の目盛りの列に札で出す（点数図の札と同じ見た目:
            # 地は暗い色、字は線の色。裏の目盛りの数字は札で隠れる）。
            x_tags: list[tuple[float, str]] = [(base_price, "#FFD700")]
            if daily_iv and daily_iv > 0:
                for mult in (0.5, 1.0, 1.5, 2.0):
                    upper: float = base_price * (1 + daily_iv * mult)
                    lower: float = base_price * (1 - daily_iv * mult)
                    self.pnl_ax.axvline(
                        x=upper, color="#FF4B4B", linestyle="--",
                        linewidth=1.5, alpha=0.4,
                    )
                    self.pnl_ax.axvline(
                        x=lower, color="#4BFFFF", linestyle="--",
                        linewidth=1.5, alpha=0.4,
                    )
                    x_tags.append((upper, "#FF4B4B"))
                    x_tags.append((lower, "#4BFFFF"))
            self._draw_sigma_x_tags(self.pnl_ax, prices, x_tags)

        # Current P&L: prefer the directly-computed total (matches the table's
        # 合計損益 and is correct per-month); fall back to interpolating the
        # curve when it isn't supplied (e.g. portfolio mode).
        if len(prices) and len(pnl_now):
            if current_pnl_value is not None:
                current_pnl: float = current_pnl_value
            else:
                current_pnl = float(np.interp(current_price, prices, pnl_now))
            pnl_label: str = f"現在損益: {current_pnl:.3f}"
            if fut_diff is not None and iv_diff is not None:
                pnl_label += f"  先物差: {fut_diff:+.0f}  IV差: {iv_diff:+.2f}"
            if base_price:
                pnl_label += f"  先物前日差: {current_price - base_price:+.0f}"
            self.pnl_ax.axhline(
                y=current_pnl, color="#FF66FF", linestyle=":", alpha=0.7,
                label=pnl_label,
            )
            # Value label at the left edge, styled like the mouse cursor label.
            self.pnl_ax.text(
                0.0, current_pnl, f" {pnl_label}",
                transform=self.pnl_ax.get_yaxis_transform(),
                fontsize=11, color="#FF66FF", va="center", ha="left",
                bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=3),
            )

        # Upside break-even of the IV変動 (day_adj) curve: how far the futures
        # must rise before the position stops losing once IV falls with the
        # move (gamma gain overtakes vega loss). Reported vs the current price
        # and as a multiple of the daily ATM IV (前日終値 basis).
        if len(prices) and len(pnl_day_adj) and daily_iv and daily_iv > 0 and base_price:
            be_price = self._find_upside_breakeven(prices, pnl_day_adj, current_price)
            if be_price is not None:
                sigma_mult: float = (be_price - base_price) / (base_price * daily_iv)
                be_text: str = (
                    f"上昇損益分岐(IV変動): {be_price:.0f}"
                    f"　現在比 {be_price - current_price:+.0f}"
                    f"　前日終値比 {sigma_mult:+.2f}×dailyIV"
                )
                be_color: str = "#FFD700"
            else:
                be_text = "上昇損益分岐(IV変動): 上値に交点なし（現状で利益方向 or 全域で損）"
                be_color = "#AAAAAA"
            self.pnl_ax.text(
                0.5, 0.99, be_text, transform=self.pnl_ax.transAxes,
                fontsize=10, color=be_color, ha="center", va="top",
                bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=3),
            )

        # Futures entry price markers
        if futures_entries:
            for entry_price, lots in futures_entries:
                sign: str = "+" if lots > 0 else ""
                self.pnl_ax.axvline(
                    x=entry_price, color="#8A2BE2", linestyle="--", alpha=0.9,
                    linewidth=2.2, label=f"先物建値 {sign}{lots}: {entry_price:.0f}",
                )

        title: str = "損益"
        if greeks_str:
            title += f"    {greeks_str}"
        if iv_diff is not None:
            title += f"  IV差:{iv_diff:+.2f}"
        self.pnl_ax.set_title(title)
        self._pnl_title = title
        self._sync_iv_hist_title()
        # X軸名（原資産価格）は出さない。その行に先物σの値段の札を置く。
        self.pnl_ax.set_ylabel("損益 (千円)")
        self.pnl_ax.legend(loc="upper right", fontsize=8, framealpha=0.7)
        self.pnl_ax.grid(True, alpha=0.3)

        self._init_cursor("pnl", self.pnl_ax)
        self.pnl_fig.tight_layout()
        self.pnl_canvas.draw()

    # ------------------------------------------------------------------
    #  Greeks calculation
    # ------------------------------------------------------------------
    def _calculate_sim_greeks_at_price(
        self,
        positions: list[dict],
        sim_price: float,
        ref_price: float,
        time_change: float,
        iv_per_1000: float,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Calculate aggregate Greeks at a simulated price using live OptionData."""
        iv_adj: float = iv_per_1000 / 100.0 * ((sim_price - ref_price) / 1000.0)
        pricing_model = self._get_pricing_model()
        g_now: dict[str, float] = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        g_day_same: dict[str, float] = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        g_day_adj: dict[str, float] = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

        for pos in positions:
            lots: int = pos["lots"]
            size: int = pos["size"]

            if pos["kind"] == "futures":
                fm: float = pos.get("futures_multiplier", 1.0)
                fd: float = lots * size * fm
                g_now["delta"] += fd
                g_day_same["delta"] += fd
                g_day_adj["delta"] += fd
            else:
                opt: OptionData | None = pos.get("option_data")
                if not opt or not opt.mid_impv:
                    continue

                cp: int = opt.option_type
                strike: float = opt.strike_price
                iv: float = opt.mid_impv
                rate: float = opt.interest_rate
                tte: float = opt.time_to_expiry
                adj: float = opt.underlying_adjustment
                new_underlying: float = sim_price + adj
                new_t: float = max(tte - time_change, 1e-6)
                new_iv: float = max(iv + iv_adj, 0.01)

                # Current time, current IV - use same model as T型报价
                _, delta, gamma, theta, vega = pricing_model.calculate_greeks(
                    new_underlying, strike, rate, tte, iv, cp
                )
                g_now["delta"] += delta * size * lots
                g_now["gamma"] += gamma * size * lots
                g_now["theta"] += theta * size / ANNUAL_DAYS * lots
                g_now["vega"] += vega * size / 100 * lots

                # +N days, same IV
                _, delta, gamma, theta, vega = pricing_model.calculate_greeks(
                    new_underlying, strike, rate, new_t, iv, cp
                )
                g_day_same["delta"] += delta * size * lots
                g_day_same["gamma"] += gamma * size * lots
                g_day_same["theta"] += theta * size / ANNUAL_DAYS * lots
                g_day_same["vega"] += vega * size / 100 * lots

                # +N days, IV adjusted
                _, delta, gamma, theta, vega = pricing_model.calculate_greeks(
                    new_underlying, strike, rate, new_t, new_iv, cp
                )
                g_day_adj["delta"] += delta * size * lots
                g_day_adj["gamma"] += gamma * size * lots
                g_day_adj["theta"] += theta * size / ANNUAL_DAYS * lots
                g_day_adj["vega"] += vega * size / 100 * lots

        return g_now, g_day_same, g_day_adj

    def _calculate_portfolio_greeks_at_price(
        self,
        portfolio: PortfolioData,
        sim_price: float,
        ref_price: float,
        time_change: float,
        iv_per_1000: float,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Calculate aggregate Greeks at a simulated price for portfolio mode."""
        price_ratio: float = sim_price / ref_price
        iv_adj: float = iv_per_1000 / 100.0 * ((sim_price - ref_price) / 1000.0)
        g_now: dict[str, float] = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        g_day_same: dict[str, float] = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        g_day_adj: dict[str, float] = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

        for underlying in portfolio.underlyings.values():
            if not underlying.net_pos:
                continue
            fd: float = underlying.size * underlying.net_pos
            g_now["delta"] += fd
            g_day_same["delta"] += fd
            g_day_adj["delta"] += fd

        for option in portfolio.options.values():
            if not option.net_pos or not option.mid_impv or not option.tick:
                continue
            new_underlying: float = option.underlying.mid_price * price_ratio + option.underlying_adjustment
            new_t: float = max(option.time_to_expiry - time_change, 1e-6)
            new_iv: float = max(option.mid_impv + iv_adj, 0.01)
            m: int = option.net_pos

            try:
                _, d, ga, th, ve = option.calculate_greeks(
                    new_underlying, option.strike_price, option.interest_rate,
                    option.time_to_expiry, option.mid_impv, option.option_type
                )
                g_now["delta"] += d * option.size * m
                g_now["gamma"] += ga * option.size * m
                g_now["theta"] += th * option.size / ANNUAL_DAYS * m
                g_now["vega"] += ve * option.size / 100 * m
            except Exception:
                pass

            try:
                _, d, ga, th, ve = option.calculate_greeks(
                    new_underlying, option.strike_price, option.interest_rate,
                    new_t, option.mid_impv, option.option_type
                )
                g_day_same["delta"] += d * option.size * m
                g_day_same["gamma"] += ga * option.size * m
                g_day_same["theta"] += th * option.size / ANNUAL_DAYS * m
                g_day_same["vega"] += ve * option.size / 100 * m
            except Exception:
                pass

            try:
                _, d, ga, th, ve = option.calculate_greeks(
                    new_underlying, option.strike_price, option.interest_rate,
                    new_t, new_iv, option.option_type
                )
                g_day_adj["delta"] += d * option.size * m
                g_day_adj["gamma"] += ga * option.size * m
                g_day_adj["theta"] += th * option.size / ANNUAL_DAYS * m
                g_day_adj["vega"] += ve * option.size / 100 * m
            except Exception:
                pass

        return g_now, g_day_same, g_day_adj

    # ------------------------------------------------------------------
    #  Greeks chart rendering
    # ------------------------------------------------------------------
    def _update_greeks_charts(
        self,
        prices: np.ndarray,
        greeks_data: dict[str, dict[str, list[float]]],
        current_price: float,
        days: int,
        is_sim: bool = False,
        futures_entries: list[tuple[float, int]] | None = None,
        fut_diff: float | None = None,
        iv_diff: float | None = None,
        base_price: float | None = None,
        daily_iv: float | None = None,
    ) -> None:
        """Plot Delta, Gamma, Theta charts.

        greeks_data structure:
          {"delta": {"now": [...], "day_same": [...], "day_adj": [...]},
           "gamma": {...}, "theta": {...}}
        """
        if is_sim:
            # Simulation mode: data already in correct scale
            conv: dict[str, float] = {
                "delta": 1.0,
                "gamma": 1.0,
                "theta": 1.0,
                "vega": 1.0,
            }
            ylabel: dict[str, str] = {
                "delta": "Delta",
                "gamma": "Gamma",
                "theta": "Theta (/day)",
                "vega": "Vega (/1%IV)",
            }
        else:
            # Portfolio mode: convert yen → 千円
            conv = {
                "delta": 1.0 / 1000.0,
                "gamma": 1.0 / 1000.0,
                "theta": 1.0 / 1000.0,
                "vega": 1.0 / 1000.0,
            }
            ylabel = {
                "delta": "Delta (千円/1pt)",
                "gamma": "Gamma (千円/1pt²)",
                "theta": "Theta (千円/day)",
                "vega": "Vega (千円/1%IV)",
            }

        chart_info: list[tuple] = [
            (self.delta_ax, self.delta_fig, self.delta_canvas, "delta", "Delta"),
            (self.gamma_ax, self.gamma_fig, self.gamma_canvas, "gamma", "Gamma"),
            (self.theta_ax, self.theta_fig, self.theta_canvas, "theta", "Theta"),
            (self.vega_ax, self.vega_fig, self.vega_canvas, "vega", "Vega"),
        ]

        for ax, fig, canvas, key, title in chart_info:
            ax.clear()
            series: dict[str, list[float]] = greeks_data[key]
            c: float = conv[key]

            ax.plot(
                prices, [v * c for v in series["now"]],
                color="white", linewidth=2.5, label="現在",
            )
            ax.plot(
                prices, [v * c for v in series["day_same"]],
                color="#00BFFF", linewidth=2, label=f"+{days}日(同IV)",
            )
            ax.plot(
                prices, [v * c for v in series["day_adj"]],
                color="#FFD700", linewidth=2, label=f"+{days}日(IV変動)",
            )

            ax.axvline(
                x=current_price, color="#00FFFF", linestyle=":", alpha=0.9, linewidth=2.2,
            )
            ax.axhline(y=0, color="#00E676", linestyle="-", alpha=0.6)

            # Base price (前日終値) + ATM IV daily bands (same as the 損益 tab)
            if base_price:
                ax.axvline(
                    x=base_price, color="#FFD700", linestyle=":", alpha=0.9,
                    linewidth=2.2,
                )
                gk_tags: list[tuple[float, str]] = [(base_price, "#FFD700")]
                if daily_iv and daily_iv > 0:
                    for mult in (0.5, 1.0, 1.5, 2.0):
                        gk_upper: float = base_price * (1 + daily_iv * mult)
                        gk_lower: float = base_price * (1 - daily_iv * mult)
                        ax.axvline(
                            x=gk_upper,
                            color="#FF4B4B", linestyle="--", linewidth=1.5, alpha=0.4,
                        )
                        ax.axvline(
                            x=gk_lower,
                            color="#4BFFFF", linestyle="--", linewidth=1.5, alpha=0.4,
                        )
                        gk_tags.append((gk_upper, "#FF4B4B"))
                        gk_tags.append((gk_lower, "#4BFFFF"))
                # 損益タブと同じく、線の値段をX軸の目盛りの下の行に出す
                self._draw_sigma_x_tags(ax, prices, gk_tags)

            # Futures entry price markers
            if futures_entries:
                for entry_price, lots in futures_entries:
                    sign: str = "+" if lots > 0 else ""
                    ax.axvline(
                        x=entry_price, color="#8A2BE2", linestyle="--",
                        alpha=0.9, linewidth=2.2,
                        label=f"先物建値 {sign}{lots}: {entry_price:.0f}",
                    )

            # Set tick label decimal places per Greek
            decimals: dict[str, int] = {"delta": 2, "gamma": 6, "theta": 1, "vega": 2}
            fmt: str = f"%.{decimals[key]}f"
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter(fmt))

            # Current value: the 現在 curve at the current underlying price,
            # with a cursor-style value label at the left edge.
            if len(prices):
                now_scaled: list[float] = [v * c for v in series["now"]]
                current_g: float = float(np.interp(current_price, prices, now_scaled))
                dec: int = decimals[key]
                g_label: str = f"現在{title}: {current_g:.{dec}f}"
                if fut_diff is not None and iv_diff is not None:
                    g_label += f"  先物差: {fut_diff:+.0f}  IV差: {iv_diff:+.2f}"
                if base_price:
                    g_label += f"  先物前日差: {current_price - base_price:+.0f}"
                ax.axhline(
                    y=current_g, color="#FF66FF", linestyle=":", alpha=0.7,
                    label=g_label,
                )
                ax.text(
                    0.0, current_g, f" {g_label}",
                    transform=ax.get_yaxis_transform(),
                    fontsize=11, color="#FF66FF", va="center", ha="left",
                    bbox=dict(facecolor="black", alpha=0.7, edgecolor="none", pad=3),
                )

            ax.set_title(title)
            # X軸名（原資産価格）は出さない。その行に先物σの値段の札を置く。
            ax.set_ylabel(ylabel[key])
            ax.legend(loc="upper right", fontsize=8, framealpha=0.7)
            ax.grid(True, alpha=0.3)

            self._init_cursor(key, ax)
            fig.tight_layout()
            canvas.draw()

    # ------------------------------------------------------------------
    #  Results table
    # ------------------------------------------------------------------
    def _update_table(self, table_data: list[dict], days: int, is_sim: bool = False) -> None:
        if is_sim:
            greek_headers = ["Δ", "Γ", "Θ(/day)", "V(/1%)", "IV値(%)"]
            contrib_headers = ["建値差金", "Δ寄与", "Γ寄与", "Θ寄与", "V寄与"]
        else:
            greek_headers = ["Δ(千円/pt)", "Γ(千円/pt²)", "Θ(千円/day)", "V(千円/1%)", "IV値(%)"]
            contrib_headers = ["Δ寄与(千円)", "Γ寄与(千円)", "Θ寄与(千円)", "V寄与(千円)"]
        # Sim mode adds an IV水準 label and 先物差 column after 原資産価格,
        # and 手数料 / 取引手数料 columns after 満期P&L (already subtracted from P&L).
        front_headers: list[str] = ["IV水準", "先物差"] if is_sim else []
        fee_headers: list[str] = ["手数料", "取引手数料"] if is_sim else []
        headers: list[str] = [
            "原資産価格", *front_headers, "IV変動(%)",
            "現在P&L", f"+{days}日(同IV)", f"+{days}日(IV変動)", "満期P&L", *fee_headers,
            *greek_headers,
            *contrib_headers,
        ]
        self.result_table.setColumnCount(len(headers))
        self.result_table.setRowCount(len(table_data))
        self.result_table.setHorizontalHeaderLabels(headers)

        for row, data in enumerate(table_data):
            # (text, coloured?) so colouring survives the optional extra columns.
            cells: list[tuple[str, bool]] = [(f"{data['price']:.0f}", False)]
            if is_sim:
                cells.append((data.get("iv_level", ""), False))
                cells.append((f"{data.get('fut_diff', 0):+.0f}", True))
            cells.append((f"{data['iv_change']:+.1f}", False))
            cells.append((f"{data['pnl_now']:.1f}", True))
            cells.append((f"{data['pnl_day_same']:.1f}", True))
            cells.append((f"{data['pnl_day_adj']:.1f}", True))
            cells.append((f"{data['pnl_expiry']:.1f}", True))
            if is_sim:
                cells.append((f"{data.get('fee_actual', 0):.3f}", False))
                cells.append((f"{data.get('fee_trade', 0):.3f}", False))
            cells.append((f"{data['delta']:.2f}", False))
            cells.append((f"{data['gamma']:.6f}", False))
            cells.append((f"{data['theta']:.2f}", False))
            cells.append((f"{data['vega']:.2f}", False))
            cells.append((f"{data['iv_value']:+.2f}", False))
            if is_sim:
                cells.append((f"{data.get('entry_pnl', 0):.1f}", False))
            cells.append((f"{data['delta_contrib']:.1f}", True))
            cells.append((f"{data['gamma_contrib']:.1f}", True))
            cells.append((f"{data['theta_contrib']:.1f}", True))
            cells.append((f"{data['vega_contrib']:.1f}", True))

            for col, (val, coloured) in enumerate(cells):
                item: QtWidgets.QTableWidgetItem = QtWidgets.QTableWidgetItem(val)
                item.setTextAlignment(
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
                )
                if coloured:
                    try:
                        num: float = float(val)
                        if num > 0:
                            item.setForeground(QtGui.QColor(255, 100, 100))
                        elif num < 0:
                            item.setForeground(QtGui.QColor(100, 255, 100))
                    except ValueError:
                        pass
                self.result_table.setItem(row, col, item)

        self.result_table.resizeColumnsToContents()