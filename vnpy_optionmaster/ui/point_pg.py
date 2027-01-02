"""点数図 の図（pyqtgraph）。中身は chart.py の PointFigureChart が決める。

横の値は列の番号、縦の値は箱の番号。VI は箱の高さに直して同じパネルに描き、左の軸が
その逆算で目盛りを出すので、拡大・移動しても × ○ とずれない。
"""
import math

import numpy as np
import pyqtgraph as pg

from vnpy.trader.ui import QtCore, QtGui

from .iv_hist_pg import PT
from .panel_pg import (
    CursorItem, PanelAxis, PgLayer, PgPanel, PgView, ScaleAxis, to_qcolor
)
from .payoff_pg import ValueAxis


class PointAxis(PanelAxis):
    """右の先物の値段。目盛りは1,000円刻み（広いときは粗く、拡大したときは細かく）。"""

    def __init__(self) -> None:
        super().__init__()
        self.box: float = 1.0       # 箱1つの値幅
        self.gap: float = 0.0       # 札と重なる近さ（縦の値）

    def set_box(self, box: float) -> None:
        if box != self.box:
            self.box = box
            self.picture = None
            self.update()

    def tickValues(self, lo: float, hi: float, size: float) -> list:
        yen_span: float = (hi - lo) * self.box
        most: float = min(45.0, max(size / 13, 1.0))
        steps = (1000, 2000, 5000, 10000, 20000, 50000)
        if yen_span < 5000:
            steps = (1, 2, 5, 10, 20, 50, 100, 200, 500, *steps)
            most = min(most, 10.0)
        yen: float = next((s for s in steps if yen_span / s <= most), steps[-1])
        step: float = yen / self.box
        self.gap = 13 * (hi - lo) / max(size, 1.0)
        return [(step, [
            i * step for i in range(math.ceil(lo / step), math.floor(hi / step) + 1)])]

    def tickStrings(self, values: list, _scale: float, _spacing: float) -> list[str]:
        # 札の裏になる数字だけ抜く（グリッドは残す）。最後の札は現在値で、
        # 見えている範囲の外なら端に出ている。
        lo, hi = self.range
        inset: float = self.gap * 0.7
        levels: list[float] = self.levels[:-1] + [
            min(max(y, lo + inset), hi - inset) for y in self.levels[-1:]]
        return [
            f"{v * self.box:,.0f}" if all(abs(v - y) >= self.gap for y in levels) else ""
            for v in values
        ]


class ViAxis(ScaleAxis, ValueAxis):
    """左のVIの目盛りと、今の値の札。"""

    MOST: int = 8
    GAP: float = 14 * PT            # 札どうしの間隔（px）

    def __init__(self) -> None:
        super().__init__("left")
        self.setStyle(tickLength=0)
        self.tags: list[tuple[float, str]] = []     # (値, 色)

    def set_tags(self, tags: list[tuple[float, str]]) -> None:
        if tags != self.tags:
            self.tags = tags
            self.update()

    def set_color(self, color: str) -> None:
        if color != self.tick_color:
            self.tick_color = color
            self.setTextPen(color)
            self.setPen(to_qcolor(color, 0.5))

    def places(self) -> list[tuple[float, float, str]]:
        """(札の高さ px, 値, 色)。近い2つは上下に離し、見えない値は端で止める。"""
        lo, hi = self.range
        height: float = self.geometry().height()
        if hi <= lo or height <= 0:
            return []
        half: float = self.GAP / 2
        placed: list = sorted(
            [min(max((hi - value) / (hi - lo) * height, half), height - half), value, color]
            for value, color in self.tags
        )
        if len(placed) == 2 and placed[1][0] - placed[0][0] < self.GAP:
            middle: float = (placed[0][0] + placed[1][0]) / 2
            middle = min(max(middle, self.GAP), height - self.GAP)
            # 値の大きい方を上に
            placed.sort(key=lambda item: -item[1])
            placed[0][0], placed[1][0] = middle - half, middle + half
        return [tuple(item) for item in placed]

    def paint(self, painter, option, widget) -> None:
        super().paint(painter, option, widget)
        area: QtCore.QRectF = self.mapRectFromParent(self.geometry())
        font = QtGui.QFont(painter.font())
        font.setPixelSize(round(8.5 * PT))
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        for y, value, color in self.places():
            text: str = f"{value:.2f}"
            width: float = metrics.horizontalAdvance(text) + 6
            box = QtCore.QRectF(
                area.right() - 3 - width, area.top() + y - metrics.height() / 2,
                width, metrics.height())
            painter.fillRect(box, QtGui.QColor(color))
            painter.setPen(QtGui.QColor("#101418"))
            painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, text)


class PointLayer(PgLayer):
    """× と ○ の箱を足したもの。"""

    RADIUS: float = 0.34        # 印の大きさ（箱の大きさとの比）

    def boxes(self, cells: list[tuple[int, int]], up: bool, color: str) -> None:
        """cells は (列の番号, 箱の番号)。up なら ×、でなければ ○。"""
        self._put(self._paint_boxes, cells,
                  {"color": color, "up": up, "linewidth": 1.3, "zorder": 3.0})

    def _paint_plot(self, painter, data: tuple, kwargs: dict) -> None:
        if kwargs.get("marker"):
            super()._paint_plot(painter, data, kwargs)
        else:
            self._paint_smooth(painter, data, kwargs)

    def _paint_boxes(self, painter, cells: list, kwargs: dict) -> None:
        if not cells:
            return
        columns, rows = np.asarray(cells, dtype=float).T
        seen = (
            (columns > self.x0 - 1) & (columns < self.x1 + 1)
            & (rows > self.y1 - self.height / self.sy - 2) & (rows < self.y1 + 1)
        )
        xs: list[float] = self._px(columns[seen]).tolist()
        ys: list[float] = self._py(rows[seen] + 0.5).tolist()
        rx, ry = self.RADIUS * self.sx, self.RADIUS * self.sy
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        pen = QtGui.QPen(QtGui.QColor(kwargs["color"]), kwargs["linewidth"] * PT)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        if not kwargs["up"]:
            for x, y in zip(xs, ys):
                painter.drawEllipse(QtCore.QPointF(x, y), rx, ry)
            return
        lines: list[QtCore.QLineF] = []
        for x, y in zip(xs, ys):
            lines.append(QtCore.QLineF(x - rx, y - ry, x + rx, y + ry))
            lines.append(QtCore.QLineF(x - rx, y + ry, x + rx, y - ry))
        painter.drawLines(lines)


class PointCursor(CursorItem):
    """列と箱に合わせた十字線と、その列の欄。cross は (列の番号, 箱の番号)。"""

    def paint(self, painter, _option, _widget) -> None:
        if self.cross is None:
            return
        column, row = self.cross
        view_box: pg.ViewBox = self.view.panel.view_box
        area: QtCore.QRectF = self.mapRectFromItem(view_box, view_box.rect())
        (x0, x1), (y0, y1) = view_box.viewRange()
        x: float = area.left() + (column - x0) / (x1 - x0) * area.width()
        y: float = area.bottom() - (row + 0.5 - y0) / (y1 - y0) * area.height()
        painter.setPen(QtGui.QPen(QtGui.QColor("#888888"), 1))
        if area.top() <= y <= area.bottom():
            painter.drawLine(QtCore.QLineF(area.left(), y, area.right(), y))
        if not area.left() <= x <= area.right():
            return
        painter.drawLine(QtCore.QLineF(x, area.top(), x, area.bottom()))
        on_right: bool = x <= area.left() + area.width() * 0.8
        self._label(painter, x + (8 if on_right else -8), area.top() + 6, self.box, on_right, True)


class PointPgView(PgView):
    """点数図。1つのパネルに × ○ と VI。"""

    RIGHT_PX: int = 80
    LEFT_AXIS_PX: int = 56
    BOTTOM_PX: int = 10
    GRID_ALPHA: float = 0.10

    def __init__(self) -> None:
        super().__init__()
        self.vi_axis = ViAxis()
        self.price_axis = PointAxis()
        bottom = pg.AxisItem("bottom")
        plot = self._add_plot(
            0, {"left": self.vi_axis, "right": self.price_axis, "bottom": bottom})
        bottom.setTicks([])
        bottom.setPen("#ffffff")
        bottom.setHeight(self.BOTTOM_PX)
        plot.showGrid(y=True, alpha=self.GRID_ALPHA)
        self.vi_axis.setGrid(False)
        self.price_axis.setPen("#ffffff")
        self.price_axis.setWidth(self.RIGHT_PX)
        self.panel = PgPanel(self, plot, self.price_axis, PointLayer)
        self.panel.set_label("先物")
        self.panels = [self.panel]
        self.cursor = PointCursor(self)

    def set_vi(self, lines: list[tuple[str, str]], scale: tuple[float, float] | None) -> None:
        """lines は (名前, 色)。VI = scale[0] + 箱 × scale[1]。None なら左の軸を出さない。"""
        self.vi_axis.setVisible(scale is not None)
        self.vi_axis.setWidth(self.LEFT_AXIS_PX if scale else 8)
        if scale is None:
            self.vi_axis.set_tags([])
            return
        self.vi_axis.set_scale(*scale)
        self.vi_axis.set_color(lines[0][1])
        name: str = "・".join(line[0] for line in lines)
        if name != self.vi_axis.labelText:
            self.vi_axis.setLabel(name, color=lines[0][1], **{"font-size": "9pt"})

    def plot_width(self) -> float:
        left: int = self.LEFT_AXIS_PX if self.vi_axis.isVisible() else 8
        return float(max(self.graphics.width() - self.LEFT_PX - left - self.RIGHT_PX, 1))

    def set_cursor(self, column: int, row: int, text: str) -> None:
        self.cursor.cross = (column, row)
        self.cursor.box = text
        self.cursor.update()
