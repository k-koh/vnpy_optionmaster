"""IV推移 の図（pyqtgraph）。

計算・カーソルの値・設定は chart.py の PayoffDiagramChart が持ち、ここは渡された
ものを描くだけ。更新のたびに図を作り直さず、部品の中の数値だけを入れ替える。
"""
import math
from datetime import datetime

import numpy as np
import pyqtgraph as pg

from vnpy.trader.ui import QtCore, QtGui, QtWidgets


PT: float = 100 / 72         # 1pt（100dpi の px）


def zoom_shift(
    old: list[datetime], new: list[datetime], x_range: tuple[float, float]
) -> float | None:
    """拡大中に足が増えたとき、見ている時間帯を保つための横のずらし幅。
    old / new は更新の前・後の時刻の並び。None なら全体を出し直す。"""
    if not old or not new:
        return None
    lo, hi = x_range
    last: int = len(old) - 1
    if hi >= last:                      # 右端を見ている: 新しい足を追う
        return float(len(new) - 1 - last)
    # 始まりが変わると番号がずれるので、真ん中に見えている時刻で合わせる
    middle: int = min(max(round((lo + hi) / 2), 0), last)
    try:
        return float(new.index(old[middle]) - middle)
    except ValueError:
        return None


class ResetButton(QtWidgets.QPushButton):
    """拡大・移動をやめて、最初の表示に戻すボタン。題名の右端に置く。
    動かしていない間は押せない。"""

    def __init__(self, view: QtWidgets.QWidget) -> None:
        super().__init__("表示リセット")
        self.setToolTip("拡大・移動をやめて、最初の表示に戻す（図のダブルクリックでも戻る）")
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            "QPushButton { background: #2b3038; color: #ffffff; font-size: 9pt;"
            " border: 1px solid #6a717b; border-radius: 3px; padding: 0px 10px; }"
            "QPushButton:hover { background: #3d4551; }"
            "QPushButton:pressed { background: #1c2026; }"
            "QPushButton:disabled { background: #000000; color: #555555; border-color: #333333; }")
        self.setEnabled(False)
        self.clicked.connect(lambda: view.reset_zoom())

    def title_row(self, title: QtWidgets.QLabel) -> QtWidgets.QWidget:
        """題名とこのボタンを並べた行。"""
        row = QtWidgets.QWidget()
        row.setStyleSheet("background: #000000;")
        row.setFixedHeight(title.maximumHeight())
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(4)
        layout.addWidget(title, 1)
        self.setFixedHeight(title.maximumHeight() - 4)
        layout.addWidget(self)
        return row


class IndexAxis(pg.AxisItem):
    """番号→時刻の横軸。拡大すると、見えている範囲で目盛りを振り直す。"""

    def __init__(self) -> None:
        super().__init__("bottom")
        self.times: list[datetime] = []

    def set_times(self, times: list[datetime]) -> None:
        if times != self.times:
            self.times = times
            self.picture = None
            self.update()

    def tickValues(self, lo: float, hi: float, _size: float) -> list:
        first: int = max(0, math.ceil(lo))
        last: int = min(len(self.times) - 1, math.floor(hi))
        step: int = max(1, math.ceil((last - first + 1) / 8))
        return [(step, list(range(math.ceil(first / step) * step, last + 1, step)))]

    def tickStrings(self, values: list, _scale: float, _spacing: float) -> list[str]:
        return [
            self.times[int(v)].strftime("%m/%d\n%H:%M")
            if 0 <= v < len(self.times) else "" for v in values
        ]


class OuterTicks:
    """目盛りの数字と軸の間に、小さい刻み（-）を付ける。
    pyqtgraph の刻みは、グリッドを出すとグリッド線になり、軸の外には出ない。"""

    TICK_PX: int = round(3.5 * PT)
    tick_color: str = "#ffffff"

    def generateDrawSpecs(self, painter) -> tuple | None:
        specs: tuple | None = super().generateDrawSpecs(painter)
        if specs is None:
            return None
        axis_spec, tick_specs, text_specs = specs
        area: QtCore.QRectF = self.mapRectFromParent(self.geometry())
        pen = QtGui.QPen(QtGui.QColor(self.tick_color), 1)
        marks: list[tuple] = []
        for rect, _flags, _text in text_specs:
            x, y = rect.center().x(), rect.center().y()
            marks.append((pen, *{
                "right": (pg.Point(area.left(), y), pg.Point(area.left() + self.TICK_PX, y)),
                "left": (pg.Point(area.right(), y), pg.Point(area.right() - self.TICK_PX, y)),
                "bottom": (pg.Point(x, area.top()), pg.Point(x, area.top() + self.TICK_PX)),
            }[self.orientation]))
        return axis_spec, tick_specs + marks, text_specs


class RightAxis(OuterTicks, pg.AxisItem):
    """右の縦軸。"""

    def __init__(self) -> None:
        super().__init__("right")
        self.setStyle(tickTextOffset=self.TICK_PX + 4)


class TagAxis(RightAxis):
    """右の縦軸。σ の段の数値と最新値の札を、目盛りの上に描き足す。"""

    def __init__(self) -> None:
        super().__init__()
        # (高さ, 文字, 文字の色, 地の色)
        self.tags: list[tuple[float, str, str, str]] = []
        # この高さの近くのふつうの目盛りは抜く（数字が重なるため）
        self.levels: list[float] = []

    def set_tags(self, tags: list, levels: list[float]) -> None:
        if levels != self.levels:
            self.levels = levels
            self.picture = None
        elif tags == self.tags:
            return
        self.tags = tags
        self.update()

    def tickValues(self, lo: float, hi: float, size: float) -> list:
        gap: float = 14 * abs(hi - lo) / max(size, 1.0)
        return [
            (spacing, [v for v in values if all(abs(v - y) >= gap for y in self.levels)])
            for spacing, values in super().tickValues(lo, hi, size)
        ]

    def paint(self, painter, option, widget) -> None:
        super().paint(painter, option, widget)
        lo, hi = self.range
        if not self.tags or hi <= lo:
            return
        rect: QtCore.QRectF = self.mapRectFromParent(self.geometry())
        painter.setFont(self.style["tickFont"] or painter.font())
        metrics = QtGui.QFontMetricsF(painter.font())
        height: float = metrics.height() + 2
        for value, text, color, back in self.tags:
            ratio: float = (value - lo) / (hi - lo)
            if not 0 <= ratio <= 1:         # 範囲の外なら端で止めて矢印を付ける
                text = ("↑" if ratio > 1 else "↓") + text
                ratio = min(max(ratio, 0.0), 1.0)
            y: float = rect.bottom() - ratio * rect.height()
            box = QtCore.QRectF(
                rect.left() + 3, y - height / 2, metrics.horizontalAdvance(text) + 6, height
            )
            painter.fillRect(box, QtGui.QColor(back))
            painter.setPen(QtGui.QColor(color))
            painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, text)


class FullViewItem(pg.GraphicsObject):
    """パネル全体を自分の範囲とする部品の土台。"""

    def viewRangeChanged(self) -> None:
        self.prepareGeometryChange()

    def boundingRect(self) -> QtCore.QRectF:
        return self.viewRect() or QtCore.QRectF()


class BandItem(FullViewItem):
    """パネルの高さいっぱいの帯（上向きの塗り）と縦線（セッションの変わり目）。"""

    def __init__(self) -> None:
        super().__init__()
        self.bands: list[tuple[float, float, str]] = []
        self.lines: list[tuple[float, str]] = []

    def set_data(self, bands: list, lines: list) -> None:
        if (bands, lines) != (self.bands, self.lines):
            self.bands, self.lines = bands, lines
            self.update()

    def paint(self, painter, _option, _widget) -> None:
        view: QtCore.QRectF = self.boundingRect()
        top, height = view.top(), view.height()
        for x0, x1, color in self.bands:
            fill = QtGui.QColor(color)
            fill.setAlphaF(0.12)
            painter.fillRect(QtCore.QRectF(x0, top, x1 - x0, height), fill)
        painter.setRenderHint(painter.RenderHint.Antialiasing, False)
        for x, color in self.lines:
            line = QtGui.QColor(color)
            line.setAlphaF(0.7)
            painter.setPen(pg.mkPen(line, width=2))
            painter.drawLine(QtCore.QPointF(x, top), QtCore.QPointF(x, top + height))


class PointLabels(FullViewItem):
    """天井・底の数字。点の上か下に、画面の上で一定の大きさで出す。"""

    def __init__(self, font: QtGui.QFont) -> None:
        super().__init__()
        self.font: QtGui.QFont = QtGui.QFont(font)
        self.font.setBold(True)
        self.labels: list[tuple[float, float, str, str, bool]] = []

    def set_data(self, labels: list) -> None:
        if labels != self.labels:
            self.labels = labels
            self.update()

    def paint(self, painter, _option, _widget) -> None:
        if not self.labels:
            return
        transform = painter.transform()
        painter.resetTransform()
        painter.setFont(self.font)
        metrics = QtGui.QFontMetricsF(self.font)
        height: float = metrics.height()
        for x, y, text, color, above in self.labels:
            point: QtCore.QPointF = transform.map(QtCore.QPointF(x, y))
            width: float = metrics.horizontalAdvance(text) + 4
            box = QtCore.QRectF(
                point.x() - width / 2,
                point.y() - 9 - height if above else point.y() + 9, width, height,
            )
            painter.fillRect(box, QtGui.QColor(0, 0, 0, 150))
            painter.setPen(QtGui.QColor(color))
            painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, text)


class ThickCurve(pg.PlotCurveItem):
    """滑らかな太い線。Qt は 1px より太い滑らかな線がとても遅い（1分足の16本で
    約200ms）ので、1px の線をずらして重ね、太く見せる。"""

    # 太さ → 1px の線を置く位置（px）（1.4pt と 2.0pt の線）
    OFFSETS: dict[int, tuple] = {
        2: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
        3: ((0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)),
    }
    thickness: int = 2

    def paint(self, painter, option, widget) -> None:
        right, down = self.pixelVectors()
        if right is None or down is None:
            return
        for dx, dy in self.OFFSETS[self.thickness]:
            painter.save()
            painter.translate(dx * right.x(), dy * down.y())
            super().paint(painter, option, widget)
            painter.restore()


def cross_symbol() -> QtGui.QPainterPath:
    """線だけの ×（pyqtgraph の "x" は塗りの太い十字）。"""
    path = QtGui.QPainterPath()
    path.moveTo(-0.5, -0.5)
    path.lineTo(0.5, 0.5)
    path.moveTo(-0.5, 0.5)
    path.lineTo(0.5, -0.5)
    return path


def line_pen(color, dashes: list[float] | None = None) -> QtGui.QPen:
    pen: QtGui.QPen = pg.mkPen(color, width=1)
    if dashes:
        pen.setDashPattern(dashes)
    return pen


class CandleItem(pg.GraphicsObject):
    """先物の足。どの足も実体の中心（(始値+終値)/2）を 0 にそろえる。"""

    BODY: float = 0.62
    COLORS: tuple[str, str] = ("#ff4b4b", "#4bffff")       # 陽線（塗り）, 陰線（白抜き）

    def __init__(self) -> None:
        super().__init__()
        self.wicks: tuple[list, list] = ([], [])
        self.bodies: tuple[list, list] = ([], [])
        self.key: tuple | None = None
        self.span: float = 10.0
        self.rect: QtCore.QRectF = QtCore.QRectF()

    def set_data(self, candles: dict, index: dict) -> None:
        key: tuple = tuple((index[dt], ohlc) for dt, ohlc in candles.items())
        if key == self.key:
            return
        self.key = key
        self.wicks, self.bodies = ([], []), ([], [])
        self.span = 0.0
        for i, (o, h, low, c) in key:
            mid: float = (o + c) / 2
            side: int = 0 if c >= o else 1
            half: float = abs(c - o) / 2
            if h - mid > half:
                self.wicks[side].append(QtCore.QLineF(i, half, i, h - mid))
            if mid - low > half:
                self.wicks[side].append(QtCore.QLineF(i, low - mid, i, -half))
            # 同値の足も細い線で見せる
            self.bodies[side].append(
                QtCore.QRectF(i - self.BODY / 2, -half, self.BODY, max(half * 2, 0.5))
            )
            self.span = max(self.span, h - mid, mid - low)
        self.span = self.span or 10.0
        self.prepareGeometryChange()
        self.rect = QtCore.QRectF(-1, -self.span, len(index) + 1, self.span * 2)
        self.update()

    def boundingRect(self) -> QtCore.QRectF:
        return self.rect

    def paint(self, painter, _option, _widget) -> None:
        for side, color in enumerate(self.COLORS):
            painter.setPen(pg.mkPen(color, width=1))
            painter.setBrush(pg.mkBrush(color if side == 0 else "#000000"))
            painter.drawLines(self.wicks[side])
            painter.drawRects(self.bodies[side])


class IvHistPgView(QtWidgets.QWidget):
    """上: 建IV比IV、下: 先物。

    ホイールで拡大、ドラッグで移動、ダブルクリックで全体に戻す。拡大している間は、
    更新があっても見ている時間帯を保つ（右端を見ていれば新しい足を追う）。"""

    cursor_moved = QtCore.Signal(int)       # マウスの位置の時刻の番号
    cursor_left = QtCore.Signal()

    FUT_PX: int = 375       # 先物パネルの高さ（横軸の時刻は別）。窓が低ければ縮める
    IV_MIN_PX: int = 150
    AXIS_PX: int = 36
    RIGHT_PX: int = 106

    def __init__(self) -> None:
        super().__init__()
        self.times: list[datetime] = []
        self.minutes: int = 0
        self.zoomed: bool = False
        self.full_range: tuple | None = None
        self.curves: list[tuple] = []
        self.trend_curves: list[ThickCurve] = []
        self.spots: list[tuple] = []
        self.cross: QtGui.QPainterPath = cross_symbol()
        self.legend_html: str = ""

        font = QtGui.QFont(self.font())
        font.setPointSizeF(8)
        self.title = QtWidgets.QLabel()
        self.title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.title.setStyleSheet("background: #000000; color: #ffffff; font-size: 10pt;")
        self.title.setFixedHeight(22)
        # 長い題名で窓の最小の幅が広がらないように
        self.title.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.message = QtWidgets.QLabel()
        self.message.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("background: #000000; color: #888888; font-size: 12pt;")
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("#000000")
        self.graphics.hide()
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.reset_button = ResetButton(self)
        box.addWidget(self.reset_button.title_row(self.title))
        box.addWidget(self.message, 1)
        box.addWidget(self.graphics, 1)

        layout = self.graphics.ci.layout
        layout.setContentsMargins(4, 0, 0, 0)
        layout.setSpacing(0)
        self.iv_axis, self.fut_axis = TagAxis(), TagAxis()
        self.time_axis = IndexAxis()
        self.iv_plot = self.graphics.addPlot(row=0, col=0, axisItems={"right": self.iv_axis})
        self.fut_plot = self.graphics.addPlot(
            row=1, col=0, axisItems={"right": self.fut_axis, "bottom": self.time_axis})
        self.bands: list[BandItem] = []
        self.cursor_lines: list[pg.InfiniteLine] = []
        for plot, axis in ((self.iv_plot, self.iv_axis), (self.fut_plot, self.fut_axis)):
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.hideAxis("left")
            plot.showAxis("right")
            plot.showGrid(y=True, alpha=0.12)
            axis.setWidth(self.RIGHT_PX)
            axis.setStyle(tickFont=font)
            axis.setTextPen("#ffffff")
            view = plot.getViewBox()
            view.disableAutoRange()
            view.sigRangeChangedManually.connect(self._on_zoomed)
            band = BandItem()
            band.setZValue(-20)
            plot.addItem(band, ignoreBounds=True)
            self.bands.append(band)
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(
                "#a0a0a0", width=1, style=QtCore.Qt.PenStyle.DashLine))
            line.setZValue(50)
            line.hide()
            plot.addItem(line, ignoreBounds=True)
            self.cursor_lines.append(line)
        self.iv_plot.hideAxis("bottom")
        self.time_axis.setHeight(self.AXIS_PX)
        self.time_axis.setStyle(tickFont=font)
        self.time_axis.setTextPen("#ffffff")
        self.fut_plot.setXLink(self.iv_plot)

        zero = pg.InfiniteLine(0, angle=0, pen=pg.mkPen("#aaaaaa", width=2))
        zero.setZValue(20)
        self.iv_plot.addItem(zero, ignoreBounds=True)
        fut_zero = pg.InfiniteLine(0, angle=0, pen=pg.mkPen("#aaaaaa", width=1))
        fut_zero.setZValue(-1)
        self.fut_plot.addItem(fut_zero, ignoreBounds=True)
        self.sigma_lines: list[tuple[float, pg.InfiniteLine]] = []
        for n_sigma in (1.0, 0.5, -0.5, -1.0):
            line = pg.InfiniteLine(
                angle=0, label=f"{n_sigma:+.1f}σ",
                pen=pg.mkPen(255, 255, 255, 190, width=1, style=QtCore.Qt.PenStyle.DashLine),
                labelOpts={"position": 0.0, "color": "#dddddd", "anchors": [(0, 0.5), (0, 0.5)]},
            )
            line.label.setFont(font)
            line.setZValue(21)
            self.iv_plot.addItem(line, ignoreBounds=True)
            self.sigma_lines.append((n_sigma, line))

        self.candles = CandleItem()
        self.fut_plot.addItem(self.candles, ignoreBounds=True)
        self.sigma_curve = ThickCurve(
            pen=line_pen("#ffff00"), antialias=True, connect="finite")
        self.sigma_curve.setZValue(-1)
        self.iv_plot.addItem(self.sigma_curve, ignoreBounds=True)
        self.trend_marks = pg.ScatterPlotItem(pen=pg.mkPen("#000000"), antialias=True)
        self.trend_marks.setZValue(22)
        self.trend_labels = PointLabels(font)
        self.trend_labels.setZValue(30)
        self.up_marks = pg.ScatterPlotItem(pen=None, antialias=True)
        self.up_marks.setZValue(30)
        for item in (self.trend_marks, self.trend_labels, self.up_marks):
            self.iv_plot.addItem(item, ignoreBounds=True)

        self.legend = QtWidgets.QGraphicsTextItem(self.iv_plot.getViewBox())
        self.legend.setPos(4, 0)
        self.iv_note = QtWidgets.QGraphicsTextItem(self.iv_plot.getViewBox())
        self.fut_note = QtWidgets.QGraphicsTextItem(self.fut_plot.getViewBox())
        for item in (self.legend, self.iv_note, self.fut_note):
            item.setFont(font)
            item.setDefaultTextColor(QtGui.QColor("#aaaaaa"))
            item.setZValue(60)

        self.graphics.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.graphics.scene().sigMouseClicked.connect(self._on_mouse_clicked)
        self.graphics.viewport().installEventFilter(self)
        self.iv_plot.getViewBox().sigYRangeChanged.connect(self._place_up_marks)
        self.iv_plot.getViewBox().sigResized.connect(self._place_notes)
        self.iv_plot.getViewBox().sigResized.connect(self._place_up_marks)

    # ------------------------------------------------------------------
    #  更新
    # ------------------------------------------------------------------
    def set_title(self, text: str) -> None:
        if text != self.title.text():
            self.title.setText(text)

    def show_message(self, text: str) -> None:
        """図の代わりに文を出す（描く系列が無いとき）。"""
        self.times = []
        self.zoomed = False
        self.reset_button.setEnabled(False)
        self.graphics.hide()
        self.message.setText(text)
        self.message.show()

    def set_data(
        self,
        times: list[datetime],
        minutes: int,
        lines: list[dict],
        marks_on: bool,
        candles: dict,
        sigma_line: tuple[list[float], list[float]],
        sigma_1: float,
        trends: list[dict],
        bands: list[tuple[float, float, str]],
        session_lines: list[tuple[float, str]],
        up_marks: list[tuple[float, int, bool, str]],
        tags: list[tuple[float, str, str, str]],
        legend: list[str],
        notes: tuple[str, str],
    ) -> None:
        """図の中身を入れ替える。

        lines: {xs, ys, color, dashed, start}（start: 建時刻の○を付けるか）
        sigma_line: 先物σの線（切れ目は NaN）、sigma_1: IVの1σ（0 なら段を出さない）
        trends: {x, fit, tops, bottoms}（tops / bottoms は (x, y, 文字)）
        up_marks: (位置, 下から何段目, 始まりか, 色)
        """
        count: int = len(times)
        index: dict[datetime, int] = {dt: i for i, dt in enumerate(times)}
        x_shift: float | None = None
        if self.zoomed and minutes == self.minutes:
            x_shift = zoom_shift(self.times, times, self.iv_plot.getViewBox().viewRange()[0])
        values: list[float] = [0.0]

        levels: list[float] = []
        for n_sigma, line in self.sigma_lines:
            line.setVisible(bool(sigma_1))
            if sigma_1:
                line.setValue(n_sigma * sigma_1)
                levels.append(n_sigma * sigma_1)
        values += levels

        # 大きさは pt（100dpi）
        mark_size: float = PT * min(7.0, max(4.0, 7.0 * (60 / max(count, 1)) ** 0.5))
        for i, s in enumerate(lines):
            ys = np.array(s["ys"], dtype=float)
            values += (float(ys.min()), float(ys.max()))
            self._draw_line(i, s, np.array(s["xs"], dtype=float), ys, marks_on, mark_size)
        for items in self.curves[len(lines):]:
            for item in items:
                item.hide()

        self.sigma_curve.setVisible(bool(sigma_line[0]))
        if sigma_line[0]:
            ys = np.array(sigma_line[1], dtype=float)
            self.sigma_curve.setData(np.array(sigma_line[0], dtype=float), ys)
            values += (float(np.nanmin(ys)), float(np.nanmax(ys)))

        self._draw_trends(trends, values)
        for band in self.bands:
            band.set_data(bands, session_lines)
        self.spots = up_marks
        self.candles.set_data(candles, index)
        self.iv_axis.set_tags(
            [(y, f"{y:+.2f}", "#ffffff", "#000000") for y in levels] + tags, levels)
        self._set_legend(legend)
        self.iv_note.setPlainText(notes[0])
        self.fut_note.setPlainText(notes[1])
        self._place_notes()

        self.times = times
        self.minutes = minutes
        self.time_axis.set_times(times)
        span: float = max(map(abs, values)) or 1.0
        self.full_range = (
            (-0.5, max(count - 0.5, 0.5)),
            (min(values) - span * 0.12, max(values) + span * 0.25),
            (-self.candles.span * 1.1, self.candles.span * 1.1),
        )
        if x_shift is None:
            self.reset_zoom()
        elif x_shift:
            lo, hi = self.iv_plot.getViewBox().viewRange()[0]
            self.iv_plot.setXRange(lo + x_shift, hi + x_shift, padding=0)
        self._place_up_marks()
        self.message.hide()
        self.graphics.show()

    def _draw_line(
        self, i: int, s: dict, xs: np.ndarray, ys: np.ndarray, marks_on: bool, size: float
    ) -> None:
        if i == len(self.curves):
            line = ThickCurve(antialias=True)
            # × は黒の縁取りの上に、線と同じ色で描く
            edge = pg.ScatterPlotItem(antialias=True)
            marks = pg.ScatterPlotItem(antialias=True)
            first = pg.ScatterPlotItem(antialias=True)
            for item, z in ((line, 0), (edge, 0.5), (marks, 0.505), (first, 15)):
                item.setZValue(z + i * 0.01)
                self.iv_plot.addItem(item, ignoreBounds=True)
            self.curves.append((line, edge, marks, first))
        line, edge, marks, first = self.curves[i]
        color = QtGui.QColor(s["color"])
        color.setAlphaF(0.7 if marks_on else 0.95)
        line.setData(xs, ys, pen=line_pen(color, [9, 5] if s["dashed"] else None))
        line.show()
        line.thickness = 3 if marks_on else 2
        for item, stroke, width in ((edge, "#000000", 3.6), (marks, s["color"], 1.6)):
            item.setVisible(marks_on)
            if marks_on:
                item.setData(xs, ys, symbol=self.cross, size=size,
                             brush=None, pen=pg.mkPen(stroke, width=width * PT))
        first.setVisible(s["start"])
        if s["start"]:
            first.setData(xs[:1], ys[:1], symbol="o", size=size + 4 * PT,
                          brush=None, pen=pg.mkPen(s["color"], width=1.2 * PT))

    def _draw_trends(self, trends: list[dict], values: list[float]) -> None:
        spots: list[dict] = []
        labels: list[tuple] = []
        for i, trend in enumerate(trends):
            if i == len(self.trend_curves):
                curve = ThickCurve(antialias=True, pen=line_pen("#ffffff", [2, 3]))
                curve.thickness = 3
                curve.setZValue(10)
                self.iv_plot.addItem(curve, ignoreBounds=True)
                self.trend_curves.append(curve)
            self.trend_curves[i].setData(trend["x"], trend["fit"])
            self.trend_curves[i].show()
            values += (float(trend["fit"].min()), float(trend["fit"].max()))
            for points, symbol, color, above in (
                (trend["tops"], "t", "#ff6060", True),
                (trend["bottoms"], "t1", "#00ff80", False),
            ):
                for x, y, text in points:
                    spots.append({"pos": (x, y), "symbol": symbol, "size": 11,
                                  "brush": pg.mkBrush(color)})
                    labels.append((x, y, text, color, above))
        for curve in self.trend_curves[len(trends):]:
            curve.hide()
        self.trend_marks.setData(spots)
        self.trend_labels.set_data(labels)

    def _place_up_marks(self, *_args) -> None:
        """全上向き・VI上向きの ▲▼ を、パネルの下端から決まった高さに置く。"""
        view = self.iv_plot.getViewBox()
        if not self.spots or view.height() <= 0:
            self.up_marks.clear()
            return
        bottom, top = view.viewRange()[1]
        px: float = (top - bottom) / view.height()
        self.up_marks.setData(
            [s[0] for s in self.spots], [bottom + (8 + 12 * s[1]) * px for s in self.spots],
            symbol=["t1" if s[2] else "t" for s in self.spots],
            brush=[pg.mkBrush(s[3]) for s in self.spots], size=8,
        )

    def _place_notes(self, *_args) -> None:
        for note, plot in ((self.iv_note, self.iv_plot), (self.fut_note, self.fut_plot)):
            note.setPos(plot.getViewBox().width() - note.boundingRect().width() - 4, 0)

    def _set_legend(self, rows: list[str]) -> None:
        """凡例（HTML）。中身が同じなら作り直さない。"""
        half: int = math.ceil(len(rows) / 2)
        html: str = (
            "<table cellspacing='0' cellpadding='0' "
            "style='color:#ffffff; background-color:rgba(0,0,0,150)'>"
            + "".join(
                "<tr>" + "".join(f"<td>{cell}&nbsp;&nbsp;</td>" for cell in rows[i::half])
                + "</tr>" for i in range(half)
            ) + "</table>"
        )
        if html != self.legend_html:
            self.legend_html = html
            self.legend.setHtml(html)

    # ------------------------------------------------------------------
    #  拡大・カーソル
    # ------------------------------------------------------------------
    def _on_zoomed(self, *_args) -> None:
        self.zoomed = True
        self.reset_button.setEnabled(True)

    def reset_zoom(self) -> None:
        self.zoomed = False
        self.reset_button.setEnabled(False)
        if self.full_range is None:
            return
        x_range, iv_range, fut_range = self.full_range
        self.iv_plot.setRange(xRange=x_range, yRange=iv_range, padding=0)
        self.fut_plot.setYRange(*fut_range, padding=0)

    def show_cursor(self, ix: int) -> None:
        for line in self.cursor_lines:
            line.setValue(ix)
            line.show()

    def hide_cursor(self) -> None:
        for line in self.cursor_lines:
            line.hide()

    def _on_mouse_clicked(self, event) -> None:
        if event.double():
            self.reset_zoom()

    def _on_mouse_moved(self, pos: QtCore.QPointF) -> None:
        if not self.times:
            return
        for plot in (self.iv_plot, self.fut_plot):
            view = plot.getViewBox()
            if view.sceneBoundingRect().contains(pos):
                x: float = view.mapSceneToView(pos).x()
                self.cursor_moved.emit(min(max(round(x), 0), len(self.times) - 1))
                return
        self.cursor_left.emit()

    def eventFilter(self, _watched, event) -> bool:
        if event.type() == QtCore.QEvent.Type.Leave:
            self.cursor_left.emit()
        elif event.type() == QtCore.QEvent.Type.Resize:
            total: int = event.size().height() - self.AXIS_PX
            fut: float = min(self.FUT_PX, max(total - self.IV_MIN_PX, total * 0.5))
            self.graphics.ci.layout.setRowFixedHeight(1, max(fut, 1) + self.AXIS_PX)
        return False
