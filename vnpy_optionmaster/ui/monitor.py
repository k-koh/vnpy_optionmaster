from copy import copy
from collections import defaultdict
from typing import cast

from vnpy.event import Event, EventEngine
from vnpy.trader.ui import QtWidgets, QtCore, QtGui
from vnpy.trader.ui.widget import COLOR_BID, COLOR_ASK, COLOR_BLACK
from vnpy.trader.event import (
    EVENT_TICK, EVENT_TRADE, EVENT_POSITION, EVENT_TIMER
)
from vnpy.trader.object import TickData, TradeData, PositionData
from vnpy.trader.utility import round_to

from ..engine import OptionEngine
from ..base import (
    UnderlyingData, OptionData, ChainData, PortfolioData, InstrumentData,
    EVENT_OPTION_INSTRUMENT_ADD
)


COLOR_WHITE = QtGui.QColor("white")
COLOR_POS = QtGui.QColor("yellow")
COLOR_GREEKS = QtGui.QColor("cyan")
# T型报价で Δ0.15 プット / Δ0.08 コールの銘柄に敷く背景。株価チャートの
# 線の色（プット青・コール黄）に合わせ、文字が読めるよう暗めにする。
COLOR_DELTA_PUT_BG = QtGui.QColor(30, 60, 140)
COLOR_DELTA_CALL_BG = QtGui.QColor(110, 90, 0)
# 同じく Δ0.1 プット / Δ0.1 コール（株価チャートの線の色: プット水色・コール赤）
COLOR_DELTA01_PUT_BG = QtGui.QColor(0, 95, 95)
COLOR_DELTA01_CALL_BG = QtGui.QColor(130, 20, 30)


class MonitorCell(QtWidgets.QTableWidgetItem):
    """"""

    def __init__(self, text: str = "", vt_symbol: str = "") -> None:
        """"""
        super().__init__(text)

        self.vt_symbol: str = vt_symbol

        self.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)


class IndexCell(MonitorCell):
    """"""

    def __init__(self, text: str = "", vt_symbol: str = "") -> None:
        """"""
        super().__init__(text, vt_symbol)

        self.setForeground(COLOR_BLACK)
        self.setBackground(COLOR_WHITE)


class BidCell(MonitorCell):
    """"""

    def __init__(self, text: str = "", vt_symbol: str = "") -> None:
        """"""
        super().__init__(text, vt_symbol)

        self.setForeground(COLOR_BID)


class AskCell(MonitorCell):
    """"""

    def __init__(self, text: str = "", vt_symbol: str = "") -> None:
        """"""
        super().__init__(text, vt_symbol)

        self.setForeground(COLOR_ASK)


class PosCell(MonitorCell):
    """"""

    def __init__(self, text: str = "", vt_symbol: str = "") -> None:
        """"""
        super().__init__(text, vt_symbol)

        self.setForeground(COLOR_POS)


class GreeksCell(MonitorCell):
    """"""

    def __init__(self, text: str = "", vt_symbol: str = "") -> None:
        """"""
        super().__init__(text, vt_symbol)

        self.setForeground(COLOR_GREEKS)


class MonitorTable(QtWidgets.QTableWidget):
    """"""

    def __init__(self) -> None:
        """"""
        super().__init__()

        self.init_menu()

    def init_menu(self) -> None:
        """
        Create right click menu.
        """
        self.menu: QtWidgets.QMenu = QtWidgets.QMenu(self)

        resize_action = QtGui.QAction("调整列宽", self)
        resize_action.triggered.connect(self.resizeColumnsToContents)
        self.menu.addAction(resize_action)

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        """
        Show menu with right click.
        """
        self.menu.popup(QtGui.QCursor.pos())


class OptionMarketMonitor(MonitorTable):
    """"""
    signal_tick: QtCore.Signal = QtCore.Signal(Event)
    signal_trade: QtCore.Signal = QtCore.Signal(Event)
    signal_position: QtCore.Signal = QtCore.Signal(Event)
    signal_instrument_add: QtCore.Signal = QtCore.Signal(Event)

    headers: list[dict] = [
        {"name": "symbol", "display": "代码", "cell": MonitorCell},
        {"name": "theo_vega", "display": "Vega", "cell": GreeksCell},
        {"name": "theo_theta", "display": "Theta", "cell": GreeksCell},
        {"name": "theo_gamma", "display": "Gamma", "cell": GreeksCell},
        {"name": "theo_delta", "display": "Delta", "cell": GreeksCell},
        {"name": "price_spread", "display": "差", "cell": MonitorCell},
        {"name": "open_interest", "display": "持仓量", "cell": MonitorCell},
        {"name": "volume", "display": "成交量", "cell": MonitorCell},
        {"name": "bid_impv", "display": "买隐波", "cell": BidCell},
        {"name": "bid_volume", "display": "买量", "cell": BidCell},
        {"name": "bid_price", "display": "买价", "cell": BidCell},
        {"name": "ask_price", "display": "卖价", "cell": AskCell},
        {"name": "ask_volume", "display": "卖量", "cell": AskCell},
        {"name": "ask_impv", "display": "卖隐波", "cell": AskCell},
        {"name": "net_pos", "display": "净持仓", "cell": PosCell},
    ]

    # ティックをためて、まとめて書く間隔（ミリ秒）
    REFRESH_MS: int = 100

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        """"""
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.event_engine: EventEngine = option_engine.event_engine
        self.portfolio_name: str = portfolio_name

        self.cells: dict[str, dict] = {}
        self.option_symbols: set[str] = set()
        self.underlying_option_map: dict[str, list] = defaultdict(list)
        # chain_symbol → {色を敷く銘柄の vt_symbol: (行の色, 代码の列の色)}
        self.delta_highlights: dict[str, dict[str, tuple[QtGui.QColor, QtGui.QColor]]] = {}

        # まだ表に書いていない銘柄。先物が動くと全銘柄のIVとギリシャが変わるので、
        # ティックごとには書かず、REFRESH_MS ごとに1回だけ書く。
        self._dirty_prices: set[str] = set()        # 板・出来高も変わった銘柄
        self._dirty_greeks: set[str] = set()        # IV・ギリシャが変わった銘柄
        self._refresh_timer: QtCore.QTimer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(self.REFRESH_MS)
        self._refresh_timer.timeout.connect(self.refresh_cells)

        self.init_ui()
        self.register_event()

    def init_ui(self) -> None:
        """"""
        self.setWindowTitle("T型报价")
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(self.EditTrigger.NoEditTriggers)
        self.build_table()

    def build_table(self) -> None:
        """
        Build the table UI.
        """
        self.clearContents()
        self.cells.clear()
        self.option_symbols.clear()
        self.underlying_option_map.clear()
        self.delta_highlights.clear()

        # Store option and underlying symbols
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        for option in portfolio.options.values():
            self.option_symbols.add(option.vt_symbol)
            if hasattr(option, "underlying"):
                self.underlying_option_map[option.underlying.vt_symbol].append(option.vt_symbol)

        # Get greeks decimals precision
        self.greeks_precision: str = f"{portfolio.precision}f"

        # Set table row and column numbers
        row_count: int = 0
        for chain in portfolio.chains.values():
            row_count += (1 + len(chain.indexes))
        self.setRowCount(row_count)

        column_count: int = len(self.headers) * 2 + 1
        self.setColumnCount(column_count)

        call_labels: list = [d["display"] for d in self.headers]
        put_labels: list = copy(call_labels)
        put_labels.reverse()
        labels: list = call_labels + ["行权价"] + put_labels
        self.setHorizontalHeaderLabels(labels)

        # Init cells
        strike_column: int = len(self.headers)
        current_row: int = 0

        chain_symbols: list = list(portfolio.chains.keys())
        chain_symbols.sort()

        for chain_symbol in chain_symbols:
            chain = portfolio.get_chain(chain_symbol)

            self.setItem(
                current_row,
                strike_column,
                IndexCell(chain.chain_symbol.split(".")[0])
            )

            for index in chain.indexes:
                call: OptionData = chain.calls.get(index)
                put: OptionData = chain.puts.get(index)

                if not call and not put:
                    continue

                current_row += 1

                # Call cells
                if call:
                    call_cells: dict = {}

                    for column, d in enumerate(self.headers):
                        value = getattr(call, d["name"], "")
                        cell = d["cell"](
                            text=str(value),
                            vt_symbol=call.vt_symbol
                        )
                        self.setItem(current_row, column, cell)
                        call_cells[d["name"]] = cell

                    self.cells[call.vt_symbol] = call_cells

                # Put cells
                if put:
                    put_cells: dict = {}
                    put_headers: list = copy(self.headers)
                    put_headers.reverse()

                    for column, d in enumerate(put_headers):
                        column += (strike_column + 1)
                        value = getattr(put, d["name"], "")
                        cell = d["cell"](
                            text=str(value),
                            vt_symbol=put.vt_symbol
                        )
                        self.setItem(current_row, column, cell)
                        put_cells[d["name"]] = cell

                    self.cells[put.vt_symbol] = put_cells

                # Strike cell
                strike_price = call.chain_index if call else put.chain_index
                index_cell: IndexCell = IndexCell(str(strike_price))
                self.setItem(current_row, strike_column, index_cell)

            # Move to next row
            current_row += 1

        self.update_delta_highlights()

    def update_delta_highlights(self) -> None:
        """Δ0.1 プット・コールと Δ0.15 プット / Δ0.08 コールの銘柄の行（その側の
        列）に色を敷く。

        行使価格はチェーンが値動きに合わせて選び直す（ChainData の
        eris_p_strike / eris_c_strike / delta002_p_strike / delta002_c_strike）
        ので、変わったときだけ塗り直す。同じ銘柄が両方に当たるときは、行は
        Δ0.1 の色、代码の列だけ Δ0.15 / Δ0.08 の色にして両方分かるようにする。
        """
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        if not portfolio:
            return

        for chain_symbol, chain in portfolio.chains.items():
            new: dict[str, tuple[QtGui.QColor, QtGui.QColor]] = {}
            # Δ0.1 を後に置き、重なったら行の色を Δ0.1 にする
            for options, field, color in (
                (chain.puts, "delta002_p_strike", COLOR_DELTA_PUT_BG),
                (chain.calls, "delta002_c_strike", COLOR_DELTA_CALL_BG),
                (chain.puts, "eris_p_strike", COLOR_DELTA01_PUT_BG),
                (chain.calls, "eris_c_strike", COLOR_DELTA01_CALL_BG),
            ):
                strike = getattr(chain, field, None)
                if not strike:
                    continue
                for option in options.values():
                    if option.strike_price == strike:
                        _row, symbol_color = new.get(option.vt_symbol, (color, color))
                        new[option.vt_symbol] = (color, symbol_color)
                        break

            old = self.delta_highlights.get(chain_symbol, {})
            if old == new:
                continue

            for vt_symbol in old:
                if vt_symbol not in new:
                    self._set_row_background(vt_symbol, None, None)
            for vt_symbol, (row_color, symbol_color) in new.items():
                self._set_row_background(vt_symbol, row_color, symbol_color)
            self.delta_highlights[chain_symbol] = new

    def _set_row_background(
        self,
        vt_symbol: str,
        row_color: QtGui.QColor | None,
        symbol_color: QtGui.QColor | None
    ) -> None:
        """その銘柄の側の列だけ背景を塗る（None で元に戻す）。"""
        option_cells: dict | None = self.cells.get(vt_symbol)
        if not option_cells:
            return
        for name, cell in option_cells.items():
            color = symbol_color if name == "symbol" else row_color
            cell.setBackground(QtGui.QBrush(color) if color else QtGui.QBrush())

    def register_event(self) -> None:
        """"""
        self.signal_tick.connect(self.process_tick_event)
        self.signal_trade.connect(self.process_trade_event)
        self.signal_position.connect(self.process_position_event)
        self.signal_instrument_add.connect(self.process_instrument_add_event)

        self.event_engine.register(EVENT_TICK, self.signal_tick.emit)
        self.event_engine.register(EVENT_TRADE, self.signal_trade.emit)
        self.event_engine.register(EVENT_POSITION, self.signal_position.emit)
        self.event_engine.register(
            EVENT_OPTION_INSTRUMENT_ADD, self.signal_instrument_add.emit
        )

    def process_instrument_add_event(self, event: Event) -> None:
        """"""
        option: OptionData = event.data
        if option.portfolio.name == self.portfolio_name:
            self.build_table()

    def process_tick_event(self, event: Event) -> None:
        """"""
        tick: TickData = event.data

        if tick.vt_symbol in self.option_symbols:
            self._dirty_prices.add(tick.vt_symbol)
            self._dirty_greeks.add(tick.vt_symbol)
        elif tick.vt_symbol in self.underlying_option_map:
            self._dirty_greeks.update(self.underlying_option_map[tick.vt_symbol])
        else:
            return

        # 窓を閉じている間はためるだけ（開いたときに showEvent で書く）
        if self.isVisible() and not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def refresh_cells(self) -> None:
        """たまっている銘柄を、今の値で表に書く。"""
        prices, self._dirty_prices = self._dirty_prices, set()
        greeks, self._dirty_greeks = self._dirty_greeks, set()

        for vt_symbol in prices:
            self.update_price(vt_symbol)
        for vt_symbol in greeks:
            self.update_impv(vt_symbol)
            self.update_greeks(vt_symbol)

        self.update_delta_highlights()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """閉じている間にたまったぶんを、開いたらすぐに書く。"""
        super().showEvent(event)
        self.refresh_cells()

    @staticmethod
    def _set_text(cell: QtWidgets.QTableWidgetItem, text: str) -> None:
        """変わったときだけ書く（同じ文字でも setText は描き直しになる）。"""
        if cell.text() != text:
            cell.setText(text)

    def process_trade_event(self, event: Event) -> None:
        """"""
        trade: TradeData = event.data
        self.update_pos(trade.vt_symbol)

    def process_position_event(self, event: Event) -> None:
        """"""
        position: PositionData = event.data
        self.update_pos(position.vt_symbol)

    def update_pos(self, vt_symbol: str) -> None:
        """"""
        option_cells: dict | None = self.cells.get(vt_symbol, None)
        if not option_cells:
            return

        option: OptionData = cast(OptionData, self.option_engine.get_instrument(vt_symbol))
        if not option:
            return
        self._set_text(option_cells["net_pos"], str(option.net_pos))

    def update_price(self, vt_symbol: str) -> None:
        """"""
        option_cells: dict | None = self.cells.get(vt_symbol, None)
        if not option_cells:
            return

        option: OptionData = cast(OptionData, self.option_engine.get_instrument(vt_symbol))
        if not option:
            return

        # ティックはまだ来ていないことがある。EVENT_TICK の受け手はこの表と
        # エンジンの2つで、表の方が先に呼ばれると option.tick はまだ None。
        # 板の値も、配信に入っていない項目は None で来る（kabus は変わった
        # 項目だけを送る）。どちらも落とさず空欄にする。
        tick: TickData | None = option.tick
        if tick is None:
            return

        def _price(value: float | None) -> str:
            return "" if value is None else f"{value:0.4f}"

        def _count(value: float | None) -> str:
            return "" if value is None else str(value)

        self._set_text(option_cells["bid_price"], _price(tick.bid_price_1))
        self._set_text(option_cells["bid_volume"], _count(tick.bid_volume_1))
        self._set_text(option_cells["ask_price"], _price(tick.ask_price_1))
        self._set_text(option_cells["ask_volume"], _count(tick.ask_volume_1))

        # 買値・売値のどちらかが無い（None か 0）ときは差を出さず空欄にする
        spread: float | None = None
        if tick.bid_price_1 and tick.ask_price_1:
            spread = tick.ask_price_1 - tick.bid_price_1
        self._set_text(option_cells["price_spread"], "" if spread is None else f"{spread:.0f}")

        self._set_text(option_cells["volume"], _count(tick.volume))
        self._set_text(option_cells["open_interest"], _count(tick.open_interest))

    def update_impv(self, vt_symbol: str) -> None:
        """"""
        option_cells: dict | None = self.cells.get(vt_symbol, None)
        if not option_cells:
            return

        option: OptionData = cast(OptionData, self.option_engine.get_instrument(vt_symbol))
        if not option:
            return

        self._set_text(option_cells["bid_impv"], f"{option.bid_impv * 100:.2f}")
        self._set_text(option_cells["ask_impv"], f"{option.ask_impv * 100:.2f}")

    def update_greeks(self, vt_symbol: str) -> None:
        """"""
        option_cells: dict | None = self.cells.get(vt_symbol, None)
        if not option_cells:
            return

        option: OptionData = cast(OptionData, self.option_engine.get_instrument(vt_symbol))
        if not option:
            return

        self._set_text(option_cells["theo_delta"], f"{option.theo_delta:.{self.greeks_precision}}")
        self._set_text(option_cells["theo_gamma"], f"{option.theo_gamma:.{self.greeks_precision}}")
        self._set_text(option_cells["theo_theta"], f"{option.theo_theta:.{self.greeks_precision}}")
        self._set_text(option_cells["theo_vega"], f"{option.theo_vega:.{self.greeks_precision}}")


class OptionGreeksMonitor(MonitorTable):
    """"""
    signal_tick: QtCore.Signal = QtCore.Signal(Event)
    signal_trade: QtCore.Signal = QtCore.Signal(Event)
    signal_position: QtCore.Signal = QtCore.Signal(Event)

    headers: list[dict] = [
        {"name": "long_pos", "display": "多仓", "cell": PosCell},
        {"name": "short_pos", "display": "空仓", "cell": PosCell},
        {"name": "net_pos", "display": "净仓", "cell": PosCell},
        {"name": "pos_delta", "display": "Delta", "cell": GreeksCell},
        {"name": "pos_gamma", "display": "Gamma", "cell": GreeksCell},
        {"name": "pos_theta", "display": "Theta", "cell": GreeksCell},
        {"name": "pos_vega", "display": "Vega", "cell": GreeksCell}
    ]

    ROW_DATA = OptionData | UnderlyingData | ChainData | PortfolioData

    def __init__(self, option_engine: OptionEngine, portfolio_name: str) -> None:
        """"""
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.event_engine: EventEngine = option_engine.event_engine
        self.portfolio_name: str = portfolio_name

        self.cells: dict[tuple, dict] = {}
        self.option_symbols: set[str] = set()
        self.underlying_option_map: dict[str, list] = defaultdict(list)

        self.init_ui()
        self.register_event()

    def init_ui(self) -> None:
        """"""
        self.setWindowTitle("希腊值风险")
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(self.EditTrigger.NoEditTriggers)

        # Store option and underlying symbols
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        for option in portfolio.options.values():
            self.option_symbols.add(option.vt_symbol)
            self.underlying_option_map[option.underlying.vt_symbol].append(option.vt_symbol)

        # Get greeks decimals precision
        self.greeks_precision: str = f"{portfolio.precision}f"

        # Set table row and column numbers
        row_count: int = 2

        row_count += (len(portfolio.underlyings) + 1)

        row_count += (len(portfolio.chains) + 1)

        for chain in portfolio.chains.values():
            row_count += len(chain.options)

        self.setRowCount(row_count)

        column_count: int = len(self.headers) + 2
        self.setColumnCount(column_count)

        labels: list = ["类别", "代码"] + [d["display"] for d in self.headers]
        self.setHorizontalHeaderLabels(labels)

        # Init cells
        row_settings: list = []
        row_settings.append((self.portfolio_name, "组合"))
        row_settings.append(None)

        underlying_symbols: list = list(portfolio.underlyings.keys())
        underlying_symbols.sort()
        for underlying_symbol in underlying_symbols:
            row_settings.append((underlying_symbol, "标的"))
        row_settings.append(None)

        chain_symbols: list = list(portfolio.chains.keys())
        chain_symbols.sort()
        for chain_symbol in chain_symbols:
            row_settings.append((chain_symbol, "期权链"))
        row_settings.append(None)

        option_symbols: list = list(portfolio.options.keys())
        option_symbols.sort()
        for option_symbol in option_symbols:
            row_settings.append((option_symbol, "期权"))

        for row, row_key in enumerate(row_settings):
            if not row_key:
                continue
            row_name, type_name = row_key

            type_cell: MonitorCell = MonitorCell(type_name)
            self.setItem(row, 0, type_cell)

            name = row_name.split(".")[0]
            name_cell: MonitorCell = MonitorCell(name)
            self.setItem(row, 1, name_cell)

            row_cells: dict = {}
            for column, d in enumerate(self.headers):
                cell = d["cell"]()
                self.setItem(row, column + 2, cell)
                row_cells[d["name"]] = cell
            self.cells[row_key] = row_cells

            if row_name != self.portfolio_name:
                self.hideRow(row)

        self.resizeColumnToContents(0)

    def register_event(self) -> None:
        """"""
        self.signal_tick.connect(self.process_tick_event)
        self.signal_trade.connect(self.process_trade_event)
        self.signal_position.connect(self.process_position_event)

        self.event_engine.register(EVENT_TICK, self.signal_tick.emit)
        self.event_engine.register(EVENT_TRADE, self.signal_trade.emit)
        self.event_engine.register(EVENT_POSITION, self.signal_position.emit)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """閉じている間は書かないので、開いたら全部を今の値にする。"""
        super().showEvent(event)
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)
        for underlying in portfolio.underlyings.values():
            self.update_underlying(underlying)

    def process_tick_event(self, event: Event) -> None:
        """"""
        if not self.isVisible():
            return

        tick: TickData = event.data

        if tick.vt_symbol not in self.underlying_option_map:
            return

        self.update_underlying_tick(tick.vt_symbol)

    def process_trade_event(self, event: Event) -> None:
        """"""
        if not self.isVisible():
            return

        trade: TradeData = event.data
        if trade.vt_symbol not in self.option_symbols:
            return

        self.update_pos(trade.vt_symbol)

    def process_position_event(self, event: Event) -> None:
        """"""
        if not self.isVisible():
            return

        position: PositionData = event.data
        if position.vt_symbol not in self.option_symbols:
            return

        self.update_pos(position.vt_symbol)

    def update_underlying_tick(self, vt_symbol: str) -> None:
        """"""
        self.update_underlying(
            cast(UnderlyingData, self.option_engine.get_instrument(vt_symbol))
        )

    def update_underlying(self, underlying: UnderlyingData) -> None:
        """先物と、その先物の限月・オプション・合計の行を書く。"""
        self.update_row(underlying.vt_symbol, "标的", underlying)

        for chain in underlying.chains.values():
            self.update_row(chain.chain_symbol, "期权链", chain)

            for option in chain.options.values():
                self.update_row(option.vt_symbol, "期权", option)

        portfolio: PortfolioData = underlying.portfolio
        self.update_row(portfolio.name, "组合", portfolio)

    def update_pos(self, vt_symbol: str) -> None:
        """"""
        instrument: InstrumentData = cast(InstrumentData, self.option_engine.get_instrument(vt_symbol))
        if isinstance(instrument, OptionData):
            self.update_row(vt_symbol, "期权", instrument)
        else:
            underlying: UnderlyingData = cast(UnderlyingData, instrument)
            self.update_row(vt_symbol, "标的", underlying)

        # For option, greeks of chain also needs to be updated.
        if isinstance(instrument, OptionData):
            chain: ChainData = instrument.chain
            self.update_row(chain.chain_symbol, "期权链", chain)

        portfolio: PortfolioData = instrument.portfolio
        self.update_row(portfolio.name, "组合", portfolio)

    def update_row(self, row_name: str, type_name: str, row_data: ROW_DATA) -> None:
        """"""
        row_key: tuple = (row_name, type_name)

        if row_key not in self.cells:
            row_count: int = self.rowCount()
            self.insertRow(row_count)

            type_cell: MonitorCell = MonitorCell(type_name)
            self.setItem(row_count, 0, type_cell)

            name: str = row_name.split(".")[0]
            name_cell: MonitorCell = MonitorCell(name)
            self.setItem(row_count, 1, name_cell)

            row_cells: dict = {}
            for column, d in enumerate(self.headers):
                cell: MonitorCell = d["cell"]()
                self.setItem(row_count, column + 2, cell)
                row_cells[d["name"]] = cell
            self.cells[row_key] = row_cells

        row_cells: dict = self.cells[row_key]
        row: int = self.row(row_cells["long_pos"])

        # Hide rows with no existing position
        if not row_data.long_pos and not row_data.short_pos:
            if row_name != self.portfolio_name:
                self.hideRow(row)
            return

        self.showRow(row)

        row_cells["long_pos"].setText(f"{row_data.long_pos}")
        row_cells["short_pos"].setText(f"{row_data.short_pos}")
        row_cells["net_pos"].setText(f"{row_data.net_pos}")
        row_cells["pos_delta"].setText(f"{row_data.pos_delta:.{self.greeks_precision}}")

        if not isinstance(row_data, UnderlyingData):
            row_cells["pos_gamma"].setText(f"{row_data.pos_gamma:.{self.greeks_precision}}")
            row_cells["pos_theta"].setText(f"{row_data.pos_theta:.{self.greeks_precision}}")
            row_cells["pos_vega"].setText(f"{row_data.pos_vega:.{self.greeks_precision}}")


class OptionChainMonitor(MonitorTable):
    """"""
    signal_timer: QtCore.Signal = QtCore.Signal(Event)

    def __init__(self, option_engine: OptionEngine, portfolio_name: str):
        """"""
        super().__init__()

        self.option_engine: OptionEngine = option_engine
        self.event_engine: EventEngine = option_engine.event_engine
        self.portfolio_name: str = portfolio_name

        self.cells: dict[str, dict] = {}

        self.init_ui()
        self.register_event()

    def init_ui(self) -> None:
        """"""
        self.setWindowTitle("期权链跟踪")
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(self.EditTrigger.NoEditTriggers)

        # Store option and underlying symbols
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        # Set table row and column numbers
        self.setRowCount(len(portfolio.chains))

        labels: list = ["期权链", "剩余交易日", "标的物", "升贴水"]
        self.setColumnCount(len(labels))
        self.setHorizontalHeaderLabels(labels)

        # Init cells
        chain_symbols: list = list(portfolio.chains.keys())
        chain_symbols.sort()

        for row, chain_symbol in enumerate(chain_symbols):
            chain: ChainData = portfolio.chains[chain_symbol]
            adjustment_cell: MonitorCell = MonitorCell()
            underlying_cell: MonitorCell = MonitorCell()

            self.setItem(row, 0, MonitorCell(chain.chain_symbol.split(".")[0]))
            self.setItem(row, 1, MonitorCell(f"{chain.days_to_expiry:.2f}"))
            self.setItem(row, 2, underlying_cell)
            self.setItem(row, 3, adjustment_cell)

            self.cells[chain.chain_symbol] = {
                "underlying": underlying_cell,
                "adjustment": adjustment_cell
            }

        # Additional table adjustment
        horizontal_header: QtWidgets.QHeaderView = self.horizontalHeader()
        horizontal_header.setSectionResizeMode(horizontal_header.ResizeMode.Stretch)

    def register_event(self) -> None:
        """"""
        self.signal_timer.connect(self.process_timer_event)

        self.event_engine.register(EVENT_TIMER, self.signal_timer.emit)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """閉じている間は書かないので、開いたらすぐに書く。"""
        super().showEvent(event)
        self.update_cells()

    def process_timer_event(self, event: Event) -> None:
        """"""
        if self.isVisible():
            self.update_cells()

    def update_cells(self) -> None:
        """"""
        portfolio: PortfolioData = self.option_engine.get_portfolio(self.portfolio_name)

        for chain in portfolio.chains.values():
            underlying: UnderlyingData = chain.underlying

            underlying_symbol: str = underlying.vt_symbol.split(".")[0]

            if chain.underlying_adjustment == float("inf"):
                continue

            if underlying.pricetick:
                adjustment = round_to(chain.underlying_adjustment, underlying.pricetick)
            else:
                adjustment = 0

            chain_cells: dict = self.cells[chain.chain_symbol]
            chain_cells["underlying"].setText(underlying_symbol)
            chain_cells["adjustment"].setText(str(adjustment))
