"""IV時系列 の図（pyqtgraph）。中身は chart.py の IVTimeSeriesChart が決める。

縦の値は IV。先物の足・線は、値段を IV の高さに直して同じパネルに描く（価格軸は
その逆算で目盛りを出す）ので、拡大・移動しても IV と先物はずれない。
"""
import math
from datetime import datetime

import numpy as np
import pyqtgraph as pg

from vnpy.trader.ui import QtCore, QtGui, QtWidgets

from .iv_hist_pg import PT, IndexAxis, OuterTicks, RightAxis
from .panel_pg import CursorItem, PanelAxis, PgLayer, PgPanel, PgView, ScaleAxis, to_qcolor


# 右の IV目盛りの列に出す札: (最後の点の番号, 値, 色, 最後の差分, 理論減衰か)
IvTag = tuple[int, float, str, float | None, bool]


class SeriesTimeAxis(OuterTicks, IndexAxis):
    """日時の横軸。目盛りは夜間の立会開始（無ければ等間隔）。"""

    def __init__(self) -> None:
        super().__init__()
        self.setStyle(tickTextOffset=self.TICK_PX + 2)
        self.night: list[int] = []
        self.daily: bool = False

    def set_marks(self, night: list[int], daily: bool) -> None:
        if (night, daily) != (self.night, self.daily):
            self.night, self.daily = night, daily
            self.picture = None
            self.update()

    def tickValues(self, lo: float, hi: float, size: float) -> list:
        first: int = max(0, math.ceil(lo))
        last: int = min(len(self.times) - 1, math.floor(hi))
        most: int = min(30, max(int(size // 60), 2))
        ticks: list[int] = [i for i in self.night if first <= i <= last]
        if len(ticks) < 3:                  # 日足・拡大して夜間の始まりが少ない
            ticks = list(range(first, last + 1))
        return [(1, ticks[::math.ceil(len(ticks) / most) or 1])]

    def tickStrings(self, values: list, scale: float, spacing: float) -> list[str]:
        if not self.daily:
            return super().tickStrings(values, scale, spacing)
        return [self.times[int(v)].strftime("%m/%d") for v in values]


class LeftAxis(OuterTicks, pg.AxisItem):
    """左の IV目盛り。グリッドは右の軸が出す。"""

    def __init__(self) -> None:
        super().__init__("left")
        self.setStyle(tickTextOffset=self.TICK_PX + 4, tickLength=0)


class IvAxis(RightAxis):
    """右の IV目盛りと、各線の現在値の札。"""

    GAP: float = 15.0           # 札どうしの間隔（px）
    DIFF_PX: int = round(36 * PT)   # 差分を出す位置（軸からの px）

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[IvTag] = []

    def set_tags(self, tags: list[IvTag]) -> None:
        if tags != self.tags:
            self.tags = tags
            self.picture = None         # 札の裏の目盛りが変わる
            self.update()

    def places(self) -> list[tuple[float, IvTag]]:
        """(札の高さ px, 札)。値が近い札は、重ならないよう上下にずらす。"""
        lo, hi = self.range
        height: float = self.geometry().height()
        if hi <= lo or height <= 0:
            return []
        # 拡大して見えていない値は、上下の端で止める
        items = sorted(
            ((min(max((hi - tag[1]) / (hi - lo), 0.0), 1.0) * height, -tag[1], tag)
             for tag in self.tags), key=lambda item: item[:2], reverse=True,
        )
        placed: list[float] = []
        for y, _value, _tag in items:       # 下から上へ積む
            y = min(y, height - self.GAP / 2)
            placed.append(min(y, placed[-1] - self.GAP) if placed else y)
        ceiling: float = self.GAP / 2
        for i in range(len(placed) - 1, -1, -1):    # 上にはみ出したら下へ戻す
            placed[i] = max(placed[i], ceiling)
            ceiling = placed[i] + self.GAP
        return [(y, item[2]) for y, item in zip(placed, items)]

    def generateDrawSpecs(self, painter) -> tuple | None:
        specs: tuple | None = super().generateDrawSpecs(painter)
        if specs is None:
            return None
        axis_spec, tick_specs, text_specs = specs
        top: float = self.mapRectFromParent(self.geometry()).top()
        taken: list[float] = [top + y for y, _tag in self.places()]
        return axis_spec, tick_specs, [
            spec for spec in text_specs
            if all(abs(spec[0].center().y() - y) >= self.GAP * 0.8 for y in taken)
        ]

    def paint(self, painter, option, widget) -> None:
        super().paint(painter, option, widget)
        area: QtCore.QRectF = self.mapRectFromParent(self.geometry())
        lo, hi = self.range
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        font = QtGui.QFont(self.style["tickFont"] or painter.font())
        font.setBold(True)
        center = QtCore.Qt.AlignmentFlag.AlignCenter
        for y, (_ix, value, color, diff, decay) in self.places():
            text: str = f"{value:.1f}"
            if not lo <= value <= hi:
                text = ("↑" if value > hi else "↓") + text
            font.setPixelSize(round(9 * PT))
            painter.setFont(font)
            width: float = QtGui.QFontMetricsF(font).horizontalAdvance(text) + 6
            box = QtCore.QRectF(area.left() + 4, area.top() + y - 7.5, width, 15)
            # 減衰の札は塗りつぶさず、色の枠・色の文字で本線の札と区別する
            painter.setPen(pg.mkPen(color, width=1) if decay else QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor("#000000") if decay else to_qcolor(color))
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(QtGui.QColor(color if decay else "#000000"))
            painter.drawText(box, center, text)
            if diff is not None:
                font.setPixelSize(round(8 * PT))
                painter.setFont(font)
                painter.setPen(QtGui.QColor(color))
                painter.drawText(
                    QtCore.QRectF(area.left() + self.DIFF_PX, box.top(), 36, 15),
                    center, f"{diff:+.1f}",
                )


class PriceAxis(ScaleAxis, PanelAxis):
    """先物の価格軸。パネルの IV の高さを値段に直して目盛りを出す。"""

    def __init__(self) -> None:
        super().__init__()
        self.setStyle(tickLength=0)

    def set_levels(self, levels: list[float]) -> None:
        super().set_levels([self.base + y * self.slope for y in levels])


class SeriesLayer(PgLayer):
    """帯と、最後の点から札への線を足したもの。"""

    def band(self, xs, lows, highs, color: str, alpha: float, zorder: float) -> None:
        """lows〜highs を塗る。値の無い所（nan）では切る。"""
        self._put(self._paint_band, (list(xs), list(lows), list(highs)),
                  {"color": color, "alpha": alpha, "zorder": zorder})

    def links(self, tags: list[IvTag]) -> None:
        self._put(self._paint_links, tags, {"zorder": 8.0})

    def _paint_band(self, painter, data: tuple, kwargs: dict) -> None:
        xs, lows, highs = (np.asarray(v, dtype=float) for v in data)
        keep = np.flatnonzero(~np.isnan(lows) & ~np.isnan(highs))
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(to_qcolor(kwargs["color"], kwargs["alpha"]))
        for run in np.split(keep, np.flatnonzero(np.diff(keep) > 1) + 1):
            px = self._px(xs[run])
            edge = list(zip(px, self._py(highs[run]))) + list(zip(px, self._py(lows[run])))[::-1]
            painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in edge]))

    def _paint_links(self, painter, _tags: list, _kwargs: dict) -> None:
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        for y, (ix, value, color, _diff, decay) in self.panel.view.iv_axis.places():
            if not self.y1 - self.height / self.sy <= value <= self.y1:
                continue                # 拡大して見えていない
            pen = QtGui.QPen(to_qcolor(color, 0.6 if decay else 0.9), 1)
            pen.setDashPattern([1.0, 2.0] if decay else [2.0, 2.0])
            painter.setPen(pen)
            painter.drawLine(QtCore.QLineF(self._px(ix), self._py(value), self.width, y))


class SeriesCursor(CursorItem):
    """縦線と、マウスの横の値の欄。cross は (足の番号, マウスの x, y)。"""

    def paint(self, painter, _option, _widget) -> None:
        if self.cross is None:
            return
        ix, mouse_x, mouse_y = self.cross
        view_box: pg.ViewBox = self.view.panels[0].view_box
        area: QtCore.QRectF = self.mapRectFromItem(view_box, view_box.rect())
        x0, x1 = view_box.viewRange()[0]
        x: float = area.left() + (ix - x0) / (x1 - x0) * area.width()
        if not area.left() <= x <= area.right():
            return
        pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 128), 1)
        pen.setDashPattern([4.0, 3.0])
        painter.setPen(pen)
        painter.drawLine(QtCore.QLineF(x, area.top(), x, area.bottom()))
        # 右・下の端では、欄が切れないように反対側へ出す
        on_right: bool = mouse_x <= area.left() + area.width() * 0.85
        top: float = min(max(mouse_y - 60, area.top() + 4), area.bottom() - 150)
        self._label(painter, mouse_x + (16 if on_right else -16), top, self.box, on_right, True)


class IvSeriesPgView(PgView):
    """IV時系列 の図。1つのパネルに IV と先物。右の外側が先物の価格軸。"""

    TITLE_PX: int = 24
    AXIS_PX: int = 38
    LEFT_PX: int = 0
    LEFT_AXIS_PX: int = 54
    IV_AXIS_PX: int = 92
    PRICE_AXIS_PX: int = 82
    GRID_ALPHA: float = 0.3
    PRICE_COLOR: str = "#66ff66"

    def __init__(self) -> None:
        super().__init__()
        self.title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.left_axis = LeftAxis()
        self.iv_axis = IvAxis()
        self.time_axis = SeriesTimeAxis()
        self.price_axis = PriceAxis()
        plot = self._add_plot(0, {
            "left": self.left_axis, "right": self.iv_axis, "bottom": self.time_axis,
        })
        self.left_axis.setWidth(self.LEFT_AXIS_PX)
        self.left_axis.setLabel("IV (年率%)", color="#ffffff", **{"font-size": "9pt"})
        self.iv_axis.setWidth(self.IV_AXIS_PX)
        self.time_axis.setHeight(self.AXIS_PX)
        for axis in (self.iv_axis, self.time_axis):
            axis.setGrid(round(self.GRID_ALPHA * 255))
            axis.setZValue(-1000)           # グリッドは足・線の下
        self.price_axis.setWidth(self.PRICE_AXIS_PX)
        self.price_axis.setTextPen(self.PRICE_COLOR)
        font = QtGui.QFont(self.tick_font)
        font.setPixelSize(round(10 * PT))
        for axis in (self.left_axis, self.iv_axis, self.price_axis):
            axis.setStyle(tickFont=font)
        plot.layout.addItem(self.price_axis, 2, 3)
        self.price_axis.linkToView(plot.getViewBox())

        panel = PgPanel(self, plot, self.price_axis, SeriesLayer)
        panel.set_label("先物価格", self.PRICE_COLOR)
        panel.legend.setFont(self.tick_font)
        self.panel: PgPanel = panel
        self.panels = [panel]
        # 右上の凡例（先物）
        self.price_legend = QtWidgets.QGraphicsTextItem(panel.view_box)
        self.price_legend.setFont(self.tick_font)
        self.price_legend.setZValue(20)
        panel.view_box.sigResized.connect(self._place_price_legend)
        self.cursor = SeriesCursor(self)

    def plot_width(self) -> float:
        right: int = self.IV_AXIS_PX + (
            self.PRICE_AXIS_PX if self.price_axis.isVisible() else 0)
        return float(max(self.graphics.width() - self.LEFT_AXIS_PX - right, 1))

    def set_price_scale(self, scale: tuple[float, float] | None) -> None:
        """値段 = scale[0] + IV × scale[1]。None なら先物を出さない。"""
        self.price_axis.setVisible(scale is not None)
        self.price_axis.setWidth(self.PRICE_AXIS_PX if scale else 0)
        if scale:
            self.price_axis.set_scale(*scale)

    def set_price_legend(self, rows: list[tuple[str, str, str]]) -> None:
        self.price_legend.setHtml(PgPanel.legend_table([
            f"<span style='color:{color}'>{mark}</span> {name}" for mark, color, name in rows
        ], 1))
        self._place_price_legend()

    def _place_price_legend(self, *_args) -> None:
        self.price_legend.setPos(
            self.panel.view_box.rect().width() - self.price_legend.boundingRect().width(), 0)

    def set_times(self, times: list[datetime], night: list[int], daily: bool) -> None:
        self.time_axis.set_marks(night, daily)
        self.time_axis.set_times(times)

    def set_cursor(self, ix: int, x: float, y: float, text: str) -> None:
        self.cursor.cross = (ix, x, y)
        self.cursor.box = text
        self.cursor.update()
