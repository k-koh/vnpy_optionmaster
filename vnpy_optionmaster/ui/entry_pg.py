"""エントリー判定 の図（pyqtgraph）。中身は chart.py の EntrySignalChart が決める。"""
import math

from vnpy.trader.ui import QtCore

from .iv_hist_pg import IndexAxis
from .panel_pg import CursorItem, PanelAxis, PgPanel, PgView


class EntryTimeAxis(IndexAxis):
    """時刻だけの横軸。目盛りは14個ほどで、最後の足には必ず出す。"""

    def tickValues(self, lo: float, hi: float, _size: float) -> list:
        first: int = max(0, math.ceil(lo))
        last: int = min(len(self.times) - 1, math.floor(hi))
        step: int = max(1, math.ceil((last - first + 1) / 14))
        ticks: list[int] = list(range(math.ceil(first / step) * step, last + 1, step))
        if last == len(self.times) - 1 and ticks and ticks[-1] != last:
            if last - ticks[-1] < step / 2:
                ticks.pop()             # 最後の目盛りと重なる
            ticks.append(last)
        return [(step, ticks)]

    def tickStrings(self, values: list, _scale: float, _spacing: float) -> list[str]:
        return [self.times[int(v)].strftime("%H:%M") for v in values]


class EntryPgView(PgView):
    """エントリー判定 の図。上から 先物 / 前日比IV / 枚数。"""

    def __init__(self, volume_px: float) -> None:
        super().__init__()
        self.volume_px: float = volume_px
        self.futures_share: float = 0.5
        self.all_panels: list[PgPanel] = []
        for row in range(3):
            axis = PanelAxis()
            plot = self._add_plot(row, {"right": axis})
            plot.showGrid(y=True, alpha=self.GRID_ALPHA)
            axis.setWidth(self.RIGHT_PX)
            panel = PgPanel(self, plot, axis)
            panel.legend.setFont(self.tick_font)
            if row:
                plot.setXLink(self.all_panels[0].plot)
            self.all_panels.append(panel)
        self.time_axis = EntryTimeAxis()
        self.time_axis.setStyle(tickFont=self.tick_font)
        self.time_axis.setTextPen("#9aa3ad")
        self.time_axis.setHeight(self.AXIS_PX)
        # 横軸は一番下の行に1本だけ。幅はパネルに合わせる（_place_panels）
        self.time_axis.setStyle(hideOverlappingLabels=False)    # 両端の時刻も出す
        self.graphics.addItem(self.time_axis, row=3, col=0)
        self.graphics.ci.layout.setAlignment(
            self.time_axis, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.time_axis.linkToView(self.all_panels[0].view_box)
        self.panels = self.all_panels
        self.cursor = CursorItem(self)

    def new_figure(self, show_volume: bool, futures_share: float) -> list[PgPanel]:
        """パネルの並びを決めて返す。"""
        self.futures_share = futures_share
        self.panels = self.all_panels[:3 if show_volume else 2]
        self.all_panels[2].plot.setVisible(show_volume)
        self._place_panels()
        self.show_graph()
        return self.panels

    def set_cursor(self, ix: int, panel: PgPanel, value: float, tag: str, box: str) -> None:
        self.cursor.cross = (ix, self.panels.index(panel), value, tag)
        self.cursor.box = box
        self.cursor.update()

    def _place_panels(self, size: QtCore.QSize | None = None) -> None:
        """枚数の高さは px で止め（窓を広げても太らない）、残りを比で分ける。"""
        size = size or self.graphics.size()
        self.time_axis.setFixedWidth(max(size.width() - self.LEFT_PX - self.RIGHT_PX, 1))
        total: float = max(size.height() - self.AXIS_PX, 3)
        volume: float = min(self.volume_px, total * 0.2) if len(self.panels) > 2 else 0.0
        futures: float = (total - volume) * self.futures_share
        layout = self.graphics.ci.layout
        for row, px in enumerate((futures, total - volume - futures, volume, self.AXIS_PX)):
            layout.setRowFixedHeight(row, px)
