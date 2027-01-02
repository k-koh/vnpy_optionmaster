"""エントリー判定・IV時系列・損益と Greeks ・点数図 の図の共通部品（pyqtgraph）。

図の中身を決めるのは chart.py の各チャートの update_chart。毎回、同じ順で
PgLayer の plot / text / annotate … を呼ぶと、前回と変わった部品だけを入れ替えて描く。
太さ・文字の大きさは pt（100dpi）で受け取る。
"""
import math
from collections.abc import Hashable
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg

from vnpy.trader.ui import QtCore, QtGui, QtWidgets

from .iv_hist_pg import PT, IndexAxis, ResetButton, RightAxis, ThickCurve, cross_symbol, zoom_shift


# 破線の（線, 間）。線の太さの何倍か
DASHES: dict[str, tuple[float, float]] = {"--": (3.7, 1.6), ":": (1.0, 1.65)}


def to_qcolor(color, alpha: float | None = None) -> QtGui.QColor:
    """"#rrggbb" か ("#rrggbb", 濃さ) → QColor。"""
    if not isinstance(color, str):
        color, alpha = color
    result = QtGui.QColor(color)
    if alpha is not None:
        result.setAlphaF(alpha)
    return result


def make_pen(kwargs: dict, width: float = 1) -> QtGui.QPen:
    pen = QtGui.QPen(to_qcolor(kwargs["color"], kwargs.get("alpha")), width)
    dash: tuple | None = DASHES.get(kwargs.get("linestyle", "-"))
    if dash:
        scale: float = kwargs.get("linewidth", 1.0) * PT / width
        pen.setDashPattern([max(v * scale, 1.0) for v in dash])
        pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
    return pen


def edge_alpha(linewidth: float) -> float:
    """1px で描く線の、両脇の 1px に足す濃さ。1pt は 1.39px で、1px だけでは暗く
    見える。残りの 0.39px を両脇に半分ずつ薄く足す。"""
    return min(max((linewidth * PT - 1) / 2, 0.0), 0.25)


def steps_mid(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """階段の線（drawstyle="steps-mid"）の折れ線。段は足と足の真ん中で変わる。"""
    if len(xs) < 2:
        return xs, ys
    middle = np.repeat((xs[1:] + xs[:-1]) / 2, 2)
    return np.concatenate((xs[:1], middle, xs[-1:])), np.repeat(ys, 2)


class PanelItem(QtWidgets.QGraphicsObject):
    """1つのパネルの中身。描いた画面を覚えておき、カーソルだけが動いたときは貼るだけ。"""

    def __init__(self, view_box: pg.ViewBox, layer: "PgLayer") -> None:
        super().__init__(view_box)
        self.view_box: pg.ViewBox = view_box
        self.layer: PgLayer = layer
        self.image: QtGui.QPixmap | None = None
        self.setZValue(10)
        view_box.sigResized.connect(self._on_resized)
        view_box.sigRangeChanged.connect(self.refresh)

    def _on_resized(self, *_args) -> None:
        self.prepareGeometryChange()
        self.refresh()

    def refresh(self, *_args) -> None:
        self.image = None
        self.update()

    def boundingRect(self) -> QtCore.QRectF:
        return self.view_box.rect()

    def shape(self) -> QtGui.QPainterPath:
        return QtGui.QPainterPath()         # マウスは下の ViewBox が受ける

    def paint(self, painter, _option, _widget) -> None:
        rect: QtCore.QRectF = self.boundingRect()
        if rect.width() < 1 or rect.height() < 1:
            return
        ratio: float = painter.device().devicePixelRatioF()
        if self.image is None or self.image.devicePixelRatioF() != ratio:
            image = QtGui.QPixmap(
                math.ceil(rect.width() * ratio), math.ceil(rect.height() * ratio))
            image.setDevicePixelRatio(ratio)
            image.fill(QtCore.Qt.GlobalColor.transparent)
            inner = QtGui.QPainter(image)
            self.layer.paint(inner)
            inner.end()
            self.image = image
        painter.drawPixmap(rect.topLeft(), self.image)


class PanelAxis(RightAxis):
    """右の縦軸。軸の外に出す札（現在値など）も描く。"""

    def __init__(self) -> None:
        super().__init__()
        self.enableAutoSIPrefix(False)
        self.layer: PgLayer | None = None
        self.levels: list[float] = []

    def set_levels(self, levels: list[float]) -> None:
        """札の高さ。その裏になる目盛りの数字は抜く。"""
        if levels != self.levels:
            self.levels = levels
            self.picture = None
        self.update()

    def tickValues(self, lo: float, hi: float, size: float) -> list:
        gap: float = 13 * abs(hi - lo) / max(size, 1.0)
        return [
            (spacing, [v for v in values if all(abs(v - y) >= gap for y in self.levels)])
            for spacing, values in super().tickValues(lo, hi, size)
        ]

    def paint(self, painter, option, widget) -> None:
        super().paint(painter, option, widget)
        if self.layer is not None:
            rect: QtCore.QRectF = self.mapRectFromParent(self.geometry())
            painter.save()
            painter.translate(rect.topLeft())
            self.layer.paint_outside(painter)
            painter.restore()


class ScaleAxis:
    """パネルの縦の値を別の単位に直して目盛りを出す軸。値 = base + 縦の値 × slope。"""

    base: float = 0.0
    slope: float = 1.0

    def set_scale(self, base: float, slope: float) -> None:
        if (base, slope) != (self.base, self.slope):
            self.base, self.slope = base, slope
            if self.linkedView() is not None:
                self.linkedViewChanged(self.linkedView())

    def linkedViewChanged(self, view, newRange=None) -> None:
        lo, hi = newRange if newRange is not None else view.viewRange()[1]
        self.setRange(self.base + lo * self.slope, self.base + hi * self.slope)


class PgLayer:
    """1つのパネルの部品（線・足・札）を受けて、QPainter で描く。

    前回と同じ引数の部品はそのまま使う。1つも変わらなければ描き直さない。

    共通の引数: color, alpha, linewidth(pt), linestyle("-" "--" ":"), zorder（大きいほど
    手前）。文字は fontsize(pt), fontweight, ha, va, xytext（ずらす量 pt）,
    bbox=dict(fc=地の色, alpha=濃さ), xycoords（PgPanel の Y_AXIS / AXES / LEFT / TOP）。"""

    def __init__(self, panel: "PgPanel") -> None:
        self.panel: PgPanel = panel
        self.slots: list[dict] = []
        self.changed: bool = False
        self._pos: int = 0
        self._crosses: dict[tuple, QtGui.QPixmap] = {}

    # ---- 描画のコードから呼ぶもの
    def begin(self) -> None:
        self._pos = 0
        self.changed = False

    def end(self) -> None:
        if len(self.slots) > self._pos:
            del self.slots[self._pos:]
            self.changed = True
        if self.changed:
            self.panel.item.refresh()
            self.panel.axis.set_levels(
                [slot["data"][1] for slot in self.slots if self._is_outside(slot)])

    def plot(self, xs, ys, **kwargs) -> None:
        self._put(self._paint_plot, (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)),
                  kwargs)

    def axhline(self, y: float, **kwargs) -> None:
        self._put(self._paint_hline, y, kwargs)

    def axvline(self, x: float, **kwargs) -> None:
        self._put(self._paint_vline, x, kwargs)

    def segments(self, segs: list, **kwargs) -> None:
        self._put(self._paint_segments, segs, kwargs)

    def polygons(self, verts: list, **kwargs) -> None:
        self._put(self._paint_bars, verts, kwargs)

    def text(self, x: float, y: float, text: str, **kwargs) -> None:
        self.annotate(text, (x, y), **kwargs)

    def annotate(self, text: str, xy: tuple[float, float], **kwargs) -> None:
        self._put(self._paint_text, (*xy, text), kwargs)

    def legend(self, rows: list[tuple[str, str, str]], columns: int = 4) -> None:
        """凡例。rows は (記号, 記号の色, 名前)。"""
        self.panel.set_legend([
            f"<span style='color:{color}'>{mark}</span> {name}" for mark, color, name in rows
        ], columns)

    def _put(self, paint, data, kwargs: dict) -> None:
        kwargs.setdefault("zorder", 2.0)
        slot: dict | None = self.slots[self._pos] if self._pos < len(self.slots) else None
        if slot is not None and slot["paint"] == paint and slot["kwargs"] == kwargs:
            old = slot["data"]
            if paint == self._paint_plot:
                same: bool = all(
                    np.array_equal(a, b, equal_nan=True) for a, b in zip(old, data))
            else:
                same = old == data
            if same:
                self._pos += 1
                return
        new: dict = {"paint": paint, "data": data, "kwargs": kwargs}
        if slot is None:
            self.slots.append(new)
        else:
            self.slots[self._pos] = new
        self._pos += 1
        self.changed = True

    # ---- 描く（座標はパネルの左上が 0 のピクセル）
    def _set_scale(self) -> None:
        (x0, x1), (y0, y1) = self.panel.view_box.viewRange()
        rect: QtCore.QRectF = self.panel.view_box.rect()
        self.width, self.height = rect.width(), rect.height()
        self.x0, self.y1 = x0, y1
        self.x1 = x1
        self.sx: float = self.width / (x1 - x0)
        self.sy: float = self.height / (y1 - y0)

    def _px(self, x):
        return (x - self.x0) * self.sx

    def _py(self, y):
        return (self.y1 - y) * self.sy

    @staticmethod
    def _is_outside(slot: dict) -> bool:
        """右の目盛りの列に出す札か。"""
        return slot["kwargs"].get("xycoords") == PgPanel.Y_AXIS

    def paint(self, painter: QtGui.QPainter) -> None:
        self._set_scale()
        for slot in sorted(self.slots, key=lambda s: s["kwargs"]["zorder"]):
            if not self._is_outside(slot):
                slot["paint"](painter, slot["data"], slot["kwargs"])

    def paint_outside(self, painter: QtGui.QPainter) -> None:
        self._set_scale()
        for slot in sorted(self.slots, key=lambda s: s["kwargs"]["zorder"]):
            if self._is_outside(slot):
                self._paint_tag(painter, slot["data"], slot["kwargs"])

    def _paint_plot(self, painter, data: tuple, kwargs: dict) -> None:
        xs, ys = data
        # 拡大中は見えている所だけ（画面の外まで続く破線はとても遅い）
        first: int = max(int(np.searchsorted(xs, self.x0)) - 2, 0)
        last: int = int(np.searchsorted(xs, self.x1, side="right")) + 2
        xs, ys = xs[first:last], ys[first:last]
        if not len(xs):
            return
        marker: str | None = kwargs.get("marker")
        if kwargs.get("linestyle") == "none":
            self._paint_marks(painter, xs, ys, marker, kwargs)
            return
        steps: bool = kwargs.get("drawstyle") == "steps-mid"
        if steps:
            xs, ys = steps_mid(xs, ys)
        px, py = self._px(xs), self._py(ys)
        if steps:
            px, py = np.floor(px) + 0.5, np.floor(py) + 0.5
        path: QtGui.QPainterPath = pg.arrayToQPath(px, py, connect="finite")
        thickness: int = round(kwargs.get("linewidth", 1.0) * PT)
        offsets: tuple = ThickCurve.OFFSETS.get(thickness, ((0.0, 0.0),))
        alpha: float = kwargs.get("alpha") or 1.0
        if len(offsets) == 1 and steps:
            edge: float = edge_alpha(kwargs.get("linewidth", 1.0))
            self._stroke(
                painter, path, make_pen({**kwargs, "alpha": alpha * edge}, 3), offsets, False)
        if len(offsets) == 1 or alpha >= 1.0:
            self._stroke(painter, path, make_pen(kwargs), offsets, not steps)
            return
        # 半透明のまま重ねると、重なった所が濃くなる。別の画面に濃く描いて、一度に薄める
        ratio: float = painter.device().devicePixelRatioF()
        sheet = QtGui.QPixmap(
            math.ceil(self.width * ratio), math.ceil(self.height * ratio))
        sheet.setDevicePixelRatio(ratio)
        sheet.fill(QtCore.Qt.GlobalColor.transparent)
        inner = QtGui.QPainter(sheet)
        self._stroke(inner, path, make_pen({**kwargs, "alpha": None}), offsets, not steps)
        inner.end()
        painter.setOpacity(alpha)
        painter.drawPixmap(QtCore.QPointF(0, 0), sheet)
        painter.setOpacity(1.0)

    def _paint_smooth(self, painter, data: tuple, kwargs: dict) -> None:
        """太さどおりの滑らかな線。点の少ない線用（多いと遅い）。"""
        xs, ys = data
        if not len(xs):
            return
        # 拡大中は見えている幅で切る（画面の外まで続く破線はとても遅い）
        ends: list[float] = [max(self.x0, xs[0]), min(self.x1, xs[-1])]
        if ends[0] > ends[1]:
            return
        inside = (xs > ends[0]) & (xs < ends[1])
        left, right = np.interp(ends, xs, ys)
        xs = np.concatenate((ends[:1], xs[inside], ends[1:]))
        ys = np.concatenate(([left], ys[inside], [right]))
        path: QtGui.QPainterPath = pg.arrayToQPath(
            self._px(xs), self._py(ys), connect="finite")
        pen: QtGui.QPen = make_pen(kwargs, kwargs["linewidth"] * PT)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        self._stroke(painter, path, pen, ((0.0, 0.0),), True)

    @staticmethod
    def _stroke(painter, path, pen: QtGui.QPen, offsets: tuple, smooth: bool) -> None:
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        painter.setRenderHint(painter.RenderHint.Antialiasing, smooth)
        for dx, dy in offsets:
            painter.translate(dx, dy)
            painter.drawPath(path)
            painter.translate(-dx, -dy)

    def _paint_marks(self, painter, xs, ys, marker: str, kwargs: dict) -> None:
        keep = ~np.isnan(ys)
        px, py = self._px(xs[keep]), self._py(ys[keep])
        if marker == "x":
            stamp: QtGui.QPixmap = self._cross(
                kwargs["color"], kwargs["markersize"], kwargs["markeredgewidth"],
                painter.device().devicePixelRatioF(),
            )
            half: float = stamp.width() / stamp.devicePixelRatioF() / 2
            for x, y in zip((px - half).tolist(), (py - half).tolist()):
                painter.drawPixmap(QtCore.QPointF(x, y), stamp)
            return
        # "." は markersize の半分の大きさの丸
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(to_qcolor(kwargs["color"]))
        radius: float = max(kwargs["markersize"] * PT / 4 + 0.5, 1.0)
        for x, y in zip(px.tolist(), py.tolist()):
            painter.drawEllipse(QtCore.QPointF(x, y), radius, radius)

    def _cross(self, color: str, size: float, edge: float, ratio: float) -> QtGui.QPixmap:
        """黒で縁取った × の判子。1つずつ線で描くより速い。"""
        key: tuple = (color, size, edge, ratio)
        if key not in self._crosses:
            box: int = 2 * math.ceil((size + edge + 2.0) * PT / 2) + 3
            stamp = QtGui.QPixmap(round(box * ratio), round(box * ratio))
            stamp.setDevicePixelRatio(ratio)
            stamp.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(stamp)
            painter.setRenderHint(painter.RenderHint.Antialiasing, True)
            painter.translate(box / 2, box / 2)
            painter.scale(size * PT, size * PT)
            for stroke, width in (("#000000", edge + 2.0), (color, edge)):
                pen = pg.mkPen(stroke, width=width * PT)
                pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
                painter.setPen(pen)
                painter.drawPath(cross_symbol())
            painter.end()
            self._crosses[key] = stamp
        return self._crosses[key]

    def _straight(self, painter, kwargs: dict, line: QtCore.QLineF) -> None:
        painter.setRenderHint(painter.RenderHint.Antialiasing, False)
        painter.setPen(make_pen(kwargs, max(round(kwargs.get("linewidth", 1.0) * PT), 1)))
        painter.drawLine(line)

    def _paint_hline(self, painter, y: float, kwargs: dict) -> None:
        py: float = self._py(y)
        self._straight(painter, kwargs, QtCore.QLineF(0, py, self.width, py))

    def _paint_vline(self, painter, x: float, kwargs: dict) -> None:
        px: float = self._px(x)
        self._straight(painter, kwargs, QtCore.QLineF(px, 0, px, self.height))

    def _paint_segments(self, painter, segs: list, kwargs: dict) -> None:
        painter.setRenderHint(painter.RenderHint.Antialiasing, False)
        groups: dict[str, list] = {}
        for ((ax, ay), (bx, by)), color in zip(segs, kwargs["colors"]):
            if self.x0 - 1 <= ax <= self.x1 + 1:
                groups.setdefault(color, []).append(QtCore.QLineF(
                    self._px(ax), self._py(ay), self._px(bx), self._py(by)))
        edge: float = edge_alpha(kwargs.get("linewidths", 1.0))
        for color, lines in groups.items():
            painter.setPen(QtGui.QPen(to_qcolor(color, edge), 3))
            painter.drawLines(lines)
            painter.setPen(QtGui.QPen(to_qcolor(color), 1))
            painter.drawLines(lines)

    def _paint_bars(self, painter, verts: list, kwargs: dict) -> None:
        """足の胴や棒。どれも四角なので、向かい合う角の2点だけ使う。"""
        painter.setRenderHint(painter.RenderHint.Antialiasing, False)
        faces, edges = kwargs["facecolors"], kwargs["edgecolors"]
        edge_px: int = max(round(kwargs.get("linewidths", 1.0) * PT), 1)
        batch: list[QtCore.QRectF] = []
        style: tuple | None = None

        def flush() -> None:
            if not batch:
                return
            face, edge = style
            if edge != "none" and edge_px == 1:
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.setPen(QtGui.QPen(
                    to_qcolor(edge, edge_alpha(kwargs.get("linewidths", 1.0))), 3))
                painter.drawRects(batch)
            painter.setBrush(
                QtCore.Qt.BrushStyle.NoBrush if face == "none" else to_qcolor(face))
            painter.setPen(
                QtCore.Qt.PenStyle.NoPen if edge == "none"
                else QtGui.QPen(to_qcolor(edge), edge_px))
            painter.drawRects(batch)
            batch.clear()

        for i, shape in enumerate(verts):
            (ax, ay), (bx, by) = shape[0], shape[2]
            if bx < self.x0 or ax > self.x1:
                continue
            # 重なりの順を守るため、色が続く間だけまとめる
            new: tuple = (
                faces if isinstance(faces, str) else faces[i],
                edges if isinstance(edges, str) else edges[i],
            )
            if new != style:
                flush()
                style = new
            batch.append(QtCore.QRectF(
                QtCore.QPointF(self._px(ax), self._py(by)),
                QtCore.QPointF(self._px(bx), self._py(ay)),
            ).normalized())
        flush()

    def _draw_label(
        self, painter, x: float, y: float, text: str, kwargs: dict, clamp: bool = False
    ) -> None:
        """(x, y) を基準に ha / va で置く。clamp: パネルの高さの中に収める。"""
        size: float = kwargs.get("fontsize", 10) * PT
        font = QtGui.QFont(painter.font())
        font.setPixelSize(max(round(size), 1))
        font.setBold(kwargs.get("fontweight") == "bold")
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        width: float = metrics.horizontalAdvance(text)
        height: float = metrics.height()
        if clamp:
            y = min(max(y, height / 2), self.height - height / 2)
        left: float = x - {"left": 0.0, "center": 0.5, "right": 1.0}[kwargs.get("ha", "left")] * width
        top: float = y - {"top": 0.0, "center": 0.5, "bottom": 1.0}[kwargs.get("va", "bottom")] * height
        rect = QtCore.QRectF(left, top, width, height)
        bbox: dict | None = kwargs.get("bbox")
        if bbox:
            painter.fillRect(rect.adjusted(-3, 0, 3, 0), to_qcolor(bbox["fc"], bbox.get("alpha")))
        painter.setPen(to_qcolor(kwargs["color"]))
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)

    def _paint_text(self, painter, data: tuple, kwargs: dict) -> None:
        x, y, text = data
        if kwargs.get("xycoords") == PgPanel.AXES:
            px, py = x * self.width, (1 - y) * self.height
        elif kwargs.get("xycoords") == PgPanel.LEFT:
            px, py = 0.0, self._py(y)
        else:
            if not self.x0 - 1 <= x <= self.x1 + 1:
                return
            px = self._px(x)
            py = 0.0 if kwargs.get("xycoords") == PgPanel.TOP else self._py(y)
        dx, dy = kwargs.get("xytext", (0, 0))
        self._draw_label(painter, px + dx * PT, py - dy * PT, text, kwargs)

    def _paint_tag(self, painter, data: tuple, kwargs: dict) -> None:
        """右の目盛りの列の札。拡大して範囲の外に出たとき、現在の値（zorder 6〜）は
        端で止め、σの段の値段は出さない。"""
        _x, y, text = data
        py: float = self._py(y)
        current: bool = kwargs["zorder"] >= 6
        if not current and not 0 <= py <= self.height:
            return
        py = min(max(py, 0.0), self.height)
        dx, dy = kwargs.get("xytext", (0, 0))
        self._draw_label(painter, dx * PT + 3, py - dy * PT, text, kwargs, clamp=current)


class PgPanel:
    """1つのパネル。

    x_range / y_range は「全体を出すときの範囲」。実際に見えている範囲は、拡大して
    いれば違う。"""

    # 文字・札の置き場所（xycoords）
    Y_AXIS: str = "y axis"      # 右の目盛りの列。縦は値
    AXES: str = "axes"          # 縦横とも図の割合
    LEFT: str = "left"          # 図の左端。縦は値（拡大しても左端のまま）
    TOP: str = "top"            # 図の上端。横は値（拡大しても上端のまま）

    def __init__(
        self, view: "PgView", plot: pg.PlotItem, axis: PanelAxis,
        layer_class: type[PgLayer] = PgLayer,
    ) -> None:
        self.view: PgView = view
        self.plot: pg.PlotItem = plot
        self.axis: PanelAxis = axis
        self.view_box: pg.ViewBox = plot.getViewBox()
        self.layer: PgLayer = layer_class(self)
        self.item: PanelItem = PanelItem(self.view_box, self.layer)
        axis.layer = self.layer
        self.x_range: tuple[float, float] = (0.0, 1.0)
        self.y_range: tuple[float, float] = (0.0, 1.0)
        self.legend_html: str = ""
        self.legend = QtWidgets.QGraphicsTextItem(self.view_box)
        self.legend.setPos(2, 0)
        self.legend.setZValue(20)

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """値 → 画面の位置（クリックの当たり判定用）。"""
        scene: QtCore.QPointF = self.view_box.mapViewToScene(QtCore.QPointF(x, y))
        return scene.x(), scene.y()

    def set_label(self, text: str, color: str = "#cccccc") -> None:
        """縦軸の説明。"""
        self.axis.setLabel(text.replace("\n", "<br>"), color=color, **{"font-size": "9pt"})

    @staticmethod
    def legend_table(rows: list[str], columns: int) -> str:
        return (
            "<table cellspacing='0' cellpadding='1' "
            "style='color:#ffffff; background-color:rgba(0,0,0,150)'>"
            + "".join(
                "<tr>" + "".join(f"<td>{cell}&nbsp;&nbsp;</td>" for cell in rows[i:i + columns])
                + "</tr>" for i in range(0, len(rows), columns)
            ) + "</table>"
        ) if rows else ""

    def set_legend(self, rows: list[str], columns: int = 4) -> None:
        html: str = self.legend_table(rows, columns)
        if html != self.legend_html:
            self.legend_html = html
            self.legend.setHtml(html)


class CursorItem(QtWidgets.QGraphicsObject):
    """十字線・値の札・読み出しの欄。全部のパネルの上に重ねる。"""

    def __init__(self, view: "PgView") -> None:
        super().__init__(view.graphics.ci)
        self.view: PgView = view
        self.setZValue(1000)
        # (足の番号, パネル, 高さの値, 札の文字)
        self.cross: tuple[int, int, float, str] | None = None
        self.box: str = ""

    def boundingRect(self) -> QtCore.QRectF:
        return self.view.graphics.ci.rect()

    def shape(self) -> QtGui.QPainterPath:
        return QtGui.QPainterPath()

    def _label(self, painter, x: float, y: float, text: str, right_of: bool, top: bool) -> None:
        """枠付きの文字。right_of: x の右に出す。top: y を上端にする（でなければ中央）。"""
        font = QtGui.QFont(painter.font())
        font.setPixelSize(round(8.5 * PT))
        painter.setFont(font)
        flags: int = int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
        size = QtGui.QFontMetricsF(font).boundingRect(
            QtCore.QRectF(0, 0, 2000, 2000), flags, text).size()
        width, height = size.width() + 10, size.height() + 8
        rect = QtCore.QRectF(
            x if right_of else x - width, y if top else y - height / 2, width, height)
        painter.setPen(QtGui.QColor("#5a6068"))
        painter.setBrush(QtGui.QColor(18, 22, 27, 240))
        painter.drawRoundedRect(rect, 3, 3)
        painter.setPen(QtGui.QColor("#e8e8e8"))
        painter.drawText(rect.adjusted(5, 4, -5, -4), flags, text)

    def paint(self, painter, _option, _widget) -> None:
        if self.cross is None:
            return
        ix, hovered, value, tag = self.cross
        pen = QtGui.QPen(QtGui.QColor(221, 221, 221, 140), 1)
        for i, panel in enumerate(self.view.panels):
            view_box: pg.ViewBox = panel.view_box
            area: QtCore.QRectF = self.mapRectFromItem(view_box, view_box.rect())
            (x0, x1), (y0, y1) = view_box.viewRange()
            x: float = area.left() + (ix - x0) / (x1 - x0) * area.width()
            if not area.left() <= x <= area.right():
                continue                    # 拡大して、その足が見えていない
            painter.setPen(pen)
            painter.drawLine(QtCore.QLineF(x, area.top(), x, area.bottom()))
            if i == hovered:
                y: float = area.bottom() - (value - y0) / (y1 - y0) * area.height()
                if area.top() <= y <= area.bottom():
                    painter.drawLine(QtCore.QLineF(area.left(), y, area.right(), y))
                    near_left: bool = x < area.left() + area.width() * 0.1
                    self._label(painter, x + (8 if near_left else -8), y, tag, near_left, False)
            if i == 0 and self.box:
                on_right: bool = x <= area.left() + area.width() * 0.8
                self._label(painter, x + (6 if on_right else -6), area.top() + 4,
                            self.box, on_right, True)


class PgView(QtWidgets.QWidget):
    """題名・パネル・横軸を並べた図の土台。

    ホイールで拡大、ドラッグで移動、ダブルクリックで全体に戻す。拡大している間は、
    更新があっても見ている時間帯を保つ（右端を見ていれば新しい足を追う）。
    マウスの合図が持つもの: panel, xdata, ydata（値）, x, y（画面の位置）, button。"""

    mouse_moved = QtCore.Signal(object)
    mouse_left = QtCore.Signal()
    mouse_clicked = QtCore.Signal(object)
    double_clicked = QtCore.Signal()

    TITLE_PX: int = 26
    AXIS_PX: int = 28
    RIGHT_PX: int = 76
    LEFT_PX: int = 4
    GRID_ALPHA: float = 0.14

    def __init__(self) -> None:
        super().__init__()
        self.times: list[datetime] = []
        self.key: Hashable = None
        self.zoomed: bool = False
        self._inside: bool = False

        self.tick_font = QtGui.QFont(self.font())
        self.tick_font.setPixelSize(round(8 * PT))
        self.title = QtWidgets.QLabel()
        self.title.setStyleSheet(
            "background: #000000; color: #dddddd; font-size: 11pt; padding-left: 4px;")
        self.title.setFixedHeight(self.TITLE_PX)
        self.title.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.message = QtWidgets.QLabel()
        self.message.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.message.setStyleSheet("background: #000000; color: #888888; font-size: 13pt;")
        self.message.hide()
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("#000000")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.reset_button = ResetButton(self)
        layout.addWidget(self.reset_button.title_row(self.title))
        layout.addWidget(self.message, 1)
        layout.addWidget(self.graphics, 1)

        self.graphics.ci.layout.setContentsMargins(self.LEFT_PX, 0, 0, 0)
        self.graphics.ci.layout.setSpacing(0)
        self.panels: list[PgPanel] = []
        self.time_axis: IndexAxis | None = None
        self.graphics.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.graphics.scene().sigMouseClicked.connect(self._on_mouse_clicked)
        self.graphics.viewport().installEventFilter(self)

    def _add_plot(self, row: int, axes: dict[str, pg.AxisItem]) -> pg.PlotItem:
        """axes にある軸だけを出したグラフを置く。"""
        plot = self.graphics.addPlot(row=row, col=0, axisItems=axes)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        for side in ("left", "bottom", "right"):
            plot.showAxis(side, side in axes)
        for axis in axes.values():
            axis.setStyle(tickFont=self.tick_font)
            axis.setTextPen("#ffffff")
        view_box: pg.ViewBox = plot.getViewBox()
        view_box.disableAutoRange()
        view_box.sigRangeChangedManually.connect(self._on_zoomed)
        return plot

    # ---- 更新（chart.py から）
    def plot_width(self) -> float:
        return float(max(self.graphics.width() - self.LEFT_PX - self.RIGHT_PX, 1))

    def show_message(self, text: str) -> None:
        self.times = []
        self.zoomed = False
        self.reset_button.setEnabled(False)
        self.hide_cursor()
        self.title.clear()
        self.graphics.hide()
        self.message.setText(text)
        self.message.show()

    def show_graph(self) -> None:
        self.message.hide()
        self.graphics.show()

    def finish(self, times: list[datetime], key: Hashable) -> None:
        """中身を入れ終わった。見える範囲を合わせる。key が変われば全体に戻す。"""
        shift: float | None = None
        if self.zoomed and key == self.key:
            shift = zoom_shift(self.times, times, self.panels[0].view_box.viewRange()[0])
        self.times = times
        self.key = key
        if self.time_axis is not None:
            self.time_axis.set_times(times)
        if shift is None:
            self.reset_zoom()
        elif shift:
            lo, hi = self.panels[0].view_box.viewRange()[0]
            self.panels[0].plot.setXRange(lo + shift, hi + shift, padding=0)

    def hide_cursor(self) -> None:
        if self.cursor.cross is not None:
            self.cursor.cross = None
            self.cursor.update()

    # ---- 大きさ・拡大・マウス
    def _place_panels(self, size: QtCore.QSize | None = None) -> None:
        """大きさが変わった（size は新しい大きさ）。"""

    def _on_zoomed(self, *_args) -> None:
        self.zoomed = True
        self.reset_button.setEnabled(True)

    def reset_zoom(self) -> None:
        self.zoomed = False
        self.reset_button.setEnabled(False)
        for panel in self.panels:
            panel.plot.setYRange(*panel.y_range, padding=0)
        self.panels[0].plot.setXRange(*self.panels[0].x_range, padding=0)

    def _event_at(self, pos: QtCore.QPointF, button: int = 0) -> SimpleNamespace | None:
        """パネルの中なら、その位置と値。"""
        for panel in self.panels:
            if panel.view_box.sceneBoundingRect().contains(pos):
                point: QtCore.QPointF = panel.view_box.mapSceneToView(pos)
                return SimpleNamespace(
                    panel=panel, xdata=point.x(), ydata=point.y(),
                    x=pos.x(), y=pos.y(), button=button,
                )
        return None

    def _has_data(self) -> bool:
        return bool(self.times)

    def _leave(self) -> None:
        if self._inside:
            self._inside = False
            self.mouse_left.emit()

    def _on_mouse_moved(self, pos: QtCore.QPointF) -> None:
        event = self._event_at(pos) if self._has_data() else None
        if event is None:
            self._leave()
            return
        self._inside = True
        self.mouse_moved.emit(event)

    def _on_mouse_clicked(self, click) -> None:
        if not self._has_data():
            return
        if click.double():
            self.reset_zoom()
            self.double_clicked.emit()
            return
        buttons: dict = {
            QtCore.Qt.MouseButton.LeftButton: 1, QtCore.Qt.MouseButton.RightButton: 3,
        }
        event = self._event_at(click.scenePos(), buttons.get(click.button(), 0))
        if event is not None:
            self.mouse_clicked.emit(event)

    def eventFilter(self, _watched, event) -> bool:
        if event.type() == QtCore.QEvent.Type.Leave:
            self._leave()
        elif event.type() == QtCore.QEvent.Type.Resize:
            self._place_panels(event.size())
        return False
