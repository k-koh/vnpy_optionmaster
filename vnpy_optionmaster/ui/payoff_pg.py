"""ペイオフ図 の 損益・Delta・Gamma・Theta・Vega の図（pyqtgraph）。

中身は chart.py の PayoffDiagramChart が決める。横の値は原資産価格。
label= を付けた線は凡例に出る。見える範囲は、渡された線から決める。
"""
import math
from collections.abc import Hashable

import numpy as np
import pyqtgraph as pg

from vnpy.trader.ui import QtCore, QtGui

from .iv_hist_pg import PT, OuterTicks
from .panel_pg import CursorItem, PgLayer, PgPanel, PgView, make_pen


def nice_step(span: float, most: int) -> float:
    """目盛りが most 個ほどまでに収まる、きりのよい間隔。"""
    raw: float = span / max(most, 1)
    if not (math.isfinite(raw) and raw > 0):
        return 1.0
    power: float = 10.0 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 2.5, 5, 10, 20) if m * power >= raw * (1 - 1e-9))


class ValueAxis(OuterTicks, pg.AxisItem):
    """きりのよい値だけに目盛りとグリッドを出す軸。"""

    MOST: int = 9               # 目盛りの数の上限
    # 目盛り1つに要る長さ（px）
    ROOM: dict[str, float] = {"left": 30.0, "bottom": 60.0}

    def __init__(self, side: str, decimals: int = 0) -> None:
        super().__init__(side)
        self.decimals: int = decimals
        self.enableAutoSIPrefix(False)
        self.setStyle(tickTextOffset=self.TICK_PX + (4 if side == "left" else 2))

    def set_levels(self, _levels: list[float]) -> None:
        """PgLayer から。右の列の札は使わない。"""

    def tickValues(self, lo: float, hi: float, size: float) -> list:
        most: int = min(self.MOST, max(int(size / self.ROOM[self.orientation]), 1))
        step: float = nice_step(hi - lo, most)
        return [(step, [
            i * step for i in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)
        ])]

    def tickStrings(self, values: list, _scale: float, spacing: float) -> list[str]:
        # 拡大して間隔が細かくなったら、桁を足す
        digits: int = self.decimals
        while digits < 10 and abs(round(spacing, digits) - spacing) > spacing * 1e-6:
            digits += 1
        return [f"{v:.{digits}f}" for v in values]


class PriceTagAxis(ValueAxis):
    """原資産価格の横軸。前日終値・σ の縦線の値段を、目盛りの数字の下の行に札で出す。"""

    def __init__(self) -> None:
        super().__init__("bottom")
        self.tags: list[tuple[float, str]] = []     # (値段, 色)

    def set_tags(self, tags: list[tuple[float, str]]) -> None:
        if tags != self.tags:
            self.tags = tags
            self.update()

    def paint(self, painter, option, widget) -> None:
        super().paint(painter, option, widget)
        area: QtCore.QRectF = self.mapRectFromParent(self.geometry())
        lo, hi = self.range
        font = QtGui.QFont(painter.font())
        font.setPixelSize(round(8 * PT))
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        for price, color in self.tags:
            if not lo <= price <= hi:
                continue
            text: str = f"{price:,.0f}"
            width: float = metrics.horizontalAdvance(text) + 5
            box = QtCore.QRectF(
                area.left() + (price - lo) / (hi - lo) * area.width() - width / 2,
                area.top() + 19 * PT, width, metrics.height())
            painter.fillRect(box, QtGui.QColor("#101418"))
            painter.setPen(QtGui.QColor(color))
            painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, text)


class PayoffLayer(PgLayer):
    """曲線・縦横の線・文字と、右上の凡例。"""

    MARGIN: float = 0.05        # 線の端から枠まで（全体の幅との比）
    LEGEND_FONT: int = round(8 * PT)

    def end(self) -> None:
        self.panel.x_range, self.panel.y_range = self._fit()
        self._put(self._paint_legend, [
            slot["kwargs"] for slot in self.slots[:self._pos] if "label" in slot["kwargs"]
        ], {"zorder": 5.0})
        super().end()

    def _fit(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """全体を出すときの範囲。縦線・横線は、枠の外に出るときだけ範囲を広げる。"""
        limits: list[list[float]] = [[], []]
        shown: list[tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]

        def add(side: int, values: list[float], force: bool) -> None:
            if not values:
                return
            limits[side] = [min(limits[side] + values), max(limits[side] + values)]
            lo, hi = shown[side]
            if force or not (lo <= values[0] and values[-1] <= hi):
                shown[side] = self._widen(*limits[side])

        for slot in self.slots[:self._pos]:
            data = slot["data"]
            if slot["paint"] == self._paint_plot:
                for side, values in enumerate(data):
                    values = values[np.isfinite(values)]
                    add(side, [float(values.min()), float(values.max())] if len(values) else [],
                        True)
            elif slot["paint"] == self._paint_vline:
                add(0, [data], False)
            elif slot["paint"] == self._paint_hline:
                add(1, [data], False)
        return shown[0], shown[1]

    @classmethod
    def _widen(cls, lo: float, hi: float) -> tuple[float, float]:
        if hi - lo <= max(abs(lo), abs(hi)) * 1e-12:    # 平らな線（全部 0 など）
            pad: float = abs(lo) * 0.05 or 0.05
            lo, hi = lo - pad, hi + pad
        margin: float = (hi - lo) * cls.MARGIN
        return lo - margin, hi + margin

    def _paint_plot(self, painter, data: tuple, kwargs: dict) -> None:
        """点は100ほどなので、太さどおりの滑らかな線で描いても速い。"""
        self._paint_smooth(painter, data, kwargs)

    def _paint_legend(self, painter, rows: list[dict], _kwargs: dict) -> None:
        if not rows:
            return
        font = QtGui.QFont(painter.font())
        font.setPixelSize(self.LEGEND_FONT)
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        em: float = 8 * PT
        line: float = max(metrics.height(), em * 1.5)
        text_x: float = em * 3.2                # 枠 0.4 + 線 2.0 + すき間 0.8
        width: float = text_x + em * 0.4 + max(
            metrics.horizontalAdvance(row["label"]) for row in rows)
        box = QtCore.QRectF(
            self.width - width - em * 0.5, em * 0.5, width, line * len(rows) + em * 0.8)
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        painter.setPen(QtGui.QPen(QtGui.QColor(204, 204, 204, 178), PT))
        painter.setBrush(QtGui.QColor(0, 0, 0, 178))
        painter.drawRoundedRect(box, em * 0.2, em * 0.2)
        for i, row in enumerate(rows):
            top: float = box.top() + em * 0.4 + line * i
            y: float = top + line / 2
            painter.setPen(make_pen(row, row["linewidth"] * PT))
            painter.drawLine(QtCore.QLineF(
                box.left() + em * 0.4, y, box.left() + em * 2.4, y))
            painter.setPen(QtGui.QColor("#ffffff"))
            painter.drawText(
                QtCore.QRectF(box.left() + text_x, top, width, line),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                row["label"])


class PayoffCursor(CursorItem):
    """マウスの位置の十字線と、左端・下端の値の札。"""

    LABEL: dict = {"fontsize": 11, "color": "#ffffff", "bbox": {"fc": "#000000", "alpha": 0.7}}

    def __init__(self, view: "PayoffPgView") -> None:
        super().__init__(view)
        self.cross: QtCore.QPointF | None = None    # マウスの位置（画面の座標）

    def paint(self, painter, _option, _widget) -> None:
        if self.cross is None:
            return
        panel: PgPanel = self.view.panel
        area: QtCore.QRectF = self.mapRectFromItem(panel.view_box, panel.view_box.rect())
        pos: QtCore.QPointF = self.mapFromScene(self.cross)
        value: QtCore.QPointF = panel.view_box.mapSceneToView(self.cross)
        painter.setPen(make_pen({"color": "#808080", "linestyle": "--", "linewidth": 0.8}))
        painter.drawLine(QtCore.QLineF(area.left(), pos.y(), area.right(), pos.y()))
        painter.drawLine(QtCore.QLineF(pos.x(), area.top(), pos.x(), area.bottom()))
        label = panel.layer._draw_label
        label(painter, pos.x(), area.bottom() + 2, f"{value.x():.0f}",
              {**self.LABEL, "ha": "center", "va": "top"})
        label(painter, area.left() + 3, pos.y(), f"{value.y():.{self.view.cursor_decimals}f}",
              {**self.LABEL, "ha": "left", "va": "center"})


class PayoffPgView(PgView):
    """原資産価格を横軸にした図1枚。"""

    TITLE_PX: int = 28
    AXIS_PX: int = 48
    GRID_ALPHA: float = 0.3

    def __init__(self, axis_decimals: int, cursor_decimals: int) -> None:
        super().__init__()
        self.cursor_decimals: int = cursor_decimals
        self.title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.value_axis = ValueAxis("left", axis_decimals)
        self.price_axis = PriceTagAxis()
        plot = self._add_plot(0, {"left": self.value_axis, "bottom": self.price_axis})
        font = QtGui.QFont(self.tick_font)
        font.setPixelSize(round(10 * PT))
        for axis in (self.value_axis, self.price_axis):
            axis.setPen(None)               # 軸の線は枠（setBorder）が描く
            axis.setTickPen("#ffffff")
            axis.setStyle(tickFont=font)
            axis.setGrid(round(self.GRID_ALPHA * 255))
            axis.setZValue(-1000)           # グリッドは線の下
        self.price_axis.setHeight(self.AXIS_PX)
        self.graphics.ci.layout.setContentsMargins(self.LEFT_PX, 0, 12, 0)
        self.panel = PgPanel(self, plot, self.value_axis, PayoffLayer)
        self.panel.view_box.setBorder("#ffffff")
        self.panels = [self.panel]
        self.cursor = PayoffCursor(self)
        self.mouse_left.connect(self.hide_cursor)
        self.panel.view_box.sigRangeChanged.connect(lambda *_: self.cursor.update())

    def set_ylabel(self, text: str) -> None:
        if text != self.value_axis.labelText:
            self.value_axis.setLabel(text, color="#ffffff", **{"font-size": "10pt"})

    def finish(self, key: Hashable) -> None:
        """中身を入れ終わった。拡大中は見ている範囲を保つ。key が変われば全体に戻す。"""
        if not self.zoomed or key != self.key:
            self.reset_zoom()
        self.key = key

    def _has_data(self) -> bool:
        return bool(self.panel.layer.slots)

    def _on_mouse_moved(self, pos: QtCore.QPointF) -> None:
        super()._on_mouse_moved(pos)
        if self._inside:
            self.cursor.cross = pos
            self.cursor.update()
