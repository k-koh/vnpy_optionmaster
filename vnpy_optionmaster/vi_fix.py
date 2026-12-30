"""日経VI固定・VI1限月固定（行使価格固定）の計算。

先物が動くと、行使価格ごとのIVが同じでも、IVカーブ上の測る位置がずれてVIが
動く。その「移動分」を、各時刻のIVカーブ（全行使価格の15分足IV）で

    移動分 = VI(その時刻の先物) − VI(基準の時点の先物)

と計算する。固定のVI = DBに記録されたVI（n225_vi / n225_vi_m1）− 移動分。
計算したVIの水準は記録値と少しずれるが、差し引きなので打ち消される。

移動分は基準の時点で変わる（基準固定の ON/OFF など）ので、DBには保存せず、
元のVIと行使価格ごとのIVから毎回計算する。
"""
import bisect
from datetime import datetime, timedelta
from time import monotonic

import numpy as np
import pandas as pd
from scipy.special import ndtr

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.database import DB_TZ, get_database

from .time import ANNUAL_DAYS, jp_calendar


# DBを読み直す間隔（秒）。形成中の15分足は記録側が毎分上書きする。
RELOAD_SECONDS: float = 30.0
# ライブの移動分を使い回す時間（秒）。描画1回で何度も呼ばれるため。
LIVE_SECONDS: float = 1.0
# 基準より前にこれだけ余分に読む（連休をはさんでも直前の足があるように）
MARGIN: timedelta = timedelta(days=7)
# 基準の直前の足がこれより古ければ、その限月はその時点で取引が無い
MAX_GAP: timedelta = timedelta(days=6)
STRIKES: range = range(10000, 150001, 1000)
GRID_STEP: float = 125.0
# 1度に計算する時刻の数（時刻×行使価格の表のメモリを抑える）
CHUNK: int = 250


def _naive(dt: datetime) -> datetime:
    """DBと同じ、DB_TZ のタイムゾーン無しの時刻にする。"""
    return dt.astimezone(DB_TZ).replace(tzinfo=None) if dt.tzinfo else dt


def last_trade_day(month: str) -> datetime:
    """限月（"2701"）の最終取引日の0時。SQ（第2金曜、休日なら前の営業日）の前営業日。"""
    first: datetime = datetime(2000 + int(month[:2]), int(month[2:]), 1)
    friday: datetime = first + timedelta(days=(4 - first.weekday()) % 7 + 7)
    sq = jp_calendar.date_to_session(friday, direction="previous")
    return jp_calendar.previous_session(sq).to_pydatetime().replace(tzinfo=None)


def shift_month(month: str, n: int) -> str:
    total: int = int(month[:2]) * 12 + int(month[2:]) - 1 + n
    return f"{total // 12:02d}{total % 12 + 1:02d}"


def front_month(dt: datetime) -> str:
    """その時刻の1限月。最終取引日の日中の引けで次の限月に替わる。"""
    month: str = dt.strftime("%y%m")
    if dt >= last_trade_day(month) + timedelta(hours=15, minutes=20):
        return shift_month(month, 1)
    return month


def smile_vi_pair(
    strikes: np.ndarray, ivs: np.ndarray,
    forwards: np.ndarray, base_forward: float, years: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """各時刻のIVカーブで、その時刻の先物でのVI と 基準の先物でのVI（%）を返す。

    ivs は 時刻×行使価格（小数、無い所は NaN）。先物がIVのある行使価格の
    範囲を出たら NaN。式は日経VIと同じ、OTMのオプション価格を 1/K² で
    重み付けした分散の合計。
    """
    count: int = len(ivs)
    now_vi = np.full(count, np.nan)
    base_vi = np.full(count, np.nan)
    # 行使価格の刻み（1000円）のままだと先物が動いたときに誤差が出るので、
    # IVを間の行使価格へ直線で補って細かくする
    grid = np.arange(strikes[0], strikes[-1] + 1, GRID_STEP)

    for lo in range(0, count, CHUNK):
        part = ivs[lo:lo + CHUNK]
        # 15分足のカーブは続けて同じことが多い（1分足など）ので1度だけ補う
        fine = np.full((len(part), len(grid)), np.nan)
        for i, row in enumerate(part):
            if i and np.array_equal(row, part[i - 1], equal_nan=True):
                fine[i] = fine[i - 1]
                continue
            ok = ~np.isnan(row)
            if ok.sum() >= 2:
                fine[i] = np.interp(
                    grid, strikes[ok], row[ok], left=np.nan, right=np.nan
                )
        years_part = years[lo:lo + CHUNK]
        vol = fine * np.sqrt(years_part)[:, None]
        has = ~np.isnan(fine)
        some = has.any(axis=1)
        low = np.where(some, grid[has.argmax(axis=1)], np.inf)
        high = np.where(some, grid[len(grid) - 1 - has[:, ::-1].argmax(axis=1)], -np.inf)

        current = forwards[lo:lo + CHUNK]
        for out, f in ((now_vi, current), (base_vi, np.full(len(part), base_forward))):
            inside = (f > low) & (f < high)         # NaN なら False
            if not inside.any():
                continue
            forward = f[inside][:, None]
            v = vol[inside]
            t = years_part[inside]
            k0 = grid[np.searchsorted(grid, forward[:, 0], side="right") - 1][:, None]
            d1 = (np.log(forward) - np.log(grid)) / v + v / 2
            call = forward * ndtr(d1) - grid * ndtr(d1 - v)
            put = call - forward + grid
            price = np.where(grid < k0, put, np.where(grid > k0, call, (call + put) / 2))
            variance = (
                2 * np.nansum(GRID_STEP / grid ** 2 * price, axis=1)
                - (forward / k0 - 1)[:, 0] ** 2
            ) / t
            out[lo:lo + CHUNK][inside] = np.sqrt(np.maximum(variance, 0.0)) * 100
    return now_vi, base_vi


class _MonthData:
    """1限月ぶんの先物の終値（1分足）と行使価格ごとのIV（15分足）。"""

    def __init__(self, month: str) -> None:
        self.month: str = month
        self.start: datetime = datetime.max
        self.loaded: float = 0.0
        self.closes: dict[datetime, float] = {}
        self.ivs: dict[datetime, dict[tuple[str, int], float]] = {}
        self.fut_dts: list[datetime] = []
        self.iv_dts: list[datetime] = []
        self.table: pd.DataFrame = pd.DataFrame()

    def load(self, start: datetime) -> None:
        """start から後ろを揃える。読んである所は読み直さず、足りない前の分と、
        最後の足から後ろだけを読む。"""
        # 取引の終わった限月は、もう増えない
        last: datetime = last_trade_day(self.month) + timedelta(days=1)
        now: datetime = _naive(datetime.now(DB_TZ))
        changed: bool = False
        if not self.loaded:
            self.start = start
            changed = self._read(start, start, min(now, last))
        else:
            if start < self.start:
                changed = self._read(start, start, min(self.start, last))
                self.start = start
            if now < last and monotonic() - self.loaded >= RELOAD_SECONDS:
                changed |= self._read(
                    self.fut_dts[-1] if self.fut_dts else self.start,
                    self.iv_dts[-1] if self.iv_dts else self.start, now,
                )
            elif not changed:
                return
        self.loaded = monotonic()
        if changed:
            self.fut_dts = sorted(self.closes)
            # 時刻×(C/P, 行使価格)。気配が欠けた所は直前の値で埋める
            self.table = pd.DataFrame.from_dict(self.ivs, orient="index").sort_index().ffill()
            self.iv_dts = list(self.table.index)

    def _read(self, fut_start: datetime, iv_start: datetime, end: datetime) -> bool:
        """DBから読んで closes / ivs に足す。何か読めたら True。"""
        database = get_database()
        prefix: str = f"nk-{self.month}"
        closes = database.load_bar_values(
            [prefix], "close_price", Exchange.JPX, Interval.MINUTE, fut_start, end,
        )
        for _symbol, dt, close in closes:
            if close and close > 0:
                self.closes[dt] = close
        ivs = database.load_bar_values(
            [f"{prefix}-{cp}-{k}" for cp in "CP" for k in STRIKES],
            "iv", Exchange.JPX, Interval.MINUTE15, iv_start, end,
        )
        for symbol, dt, iv in ivs:
            if iv and iv > 0:
                _nk, _month, cp, strike = symbol.split("-")
                self.ivs.setdefault(dt, {})[(cp, int(strike))] = iv
        return bool(closes or ivs)

    def close_before(self, dt: datetime) -> float:
        """dt より前の最後の終値。無ければ NaN。"""
        i: int = bisect.bisect_left(self.fut_dts, dt) - 1
        if i < 0 or dt - self.fut_dts[i] > MAX_GAP:
            return float("nan")
        return self.closes[self.fut_dts[i]]

    def close_at(self, dt: datetime) -> float:
        """dt 以前の最後の終値。無ければ NaN。"""
        return self.close_before(dt + timedelta(microseconds=1))


class ViFixCalculator:
    """移動分の計算。全チャートで1つを共用し、読んだデータを使い回す。"""

    def __init__(self, option_engine) -> None:
        self.option_engine = option_engine
        self._months: dict[str, _MonthData] = {}
        self._live: dict[datetime, tuple[float, tuple[float, float]]] = {}

    def clear(self) -> None:
        """読んだデータを捨てる（DBの過去の記録を直したとき用）。"""
        self._months.clear()
        self._live.clear()

    def moves(
        self, times: list[datetime], bases: list[datetime | None]
    ) -> list[tuple[float, float]]:
        """各時刻の移動分 (日経VI, VI 1限月)。計算できない所は NaN。

        times は足の終わりの時刻（その時刻より前の最後の値を使う）、
        bases はその足の基準の時刻。
        """
        result: list[tuple[float, float]] = [(float("nan"), float("nan"))] * len(times)
        groups: dict[tuple[str, datetime], list[int]] = {}
        naive_times: list[datetime] = [_naive(t) for t in times]
        for i, base in enumerate(bases):
            if base is not None:
                # 足の終わりちょうどに限月が替わるときは、まだ前の限月の値
                inside: datetime = naive_times[i] - timedelta(microseconds=1)
                groups.setdefault((front_month(inside), _naive(base)), []).append(i)
        if not groups:
            return result

        start: datetime = min(
            min(naive_times[i] for ixs in groups.values() for i in ixs),
            min(base for _month, base in groups),
        )
        for (month, base), ixs in groups.items():
            ts: list[datetime] = [naive_times[i] for i in ixs]
            pairs = [
                self._month_vis(m, ts, base, start)
                for m in (month, shift_month(month, 1))
            ]
            for i, vi, m1 in zip(ixs, *self._combine(*pairs)):
                result[i] = (float(vi), float(m1))
        return result

    def live_move(self, base: datetime | None) -> tuple[float, float]:
        """今の移動分 (日経VI, VI 1限月)。OptionMaster の今のIVと先物で計算する。"""
        if base is None:
            return float("nan"), float("nan")
        base = _naive(base)
        cached = self._live.get(base)
        if cached and monotonic() - cached[0] < LIVE_SECONDS:
            return cached[1]

        now: datetime = _naive(datetime.now(DB_TZ))
        month: str = front_month(now)
        front = self._chain(month)
        second = self._chain(shift_month(month, 1))
        pairs = []
        for m, chain in ((month, front), (shift_month(month, 1), second)):
            # 標的が1限月と同じ先物なら、その値は2限月の先物価格ではない
            own_tick: bool = chain is front or (
                getattr(chain, "underlying", None) is not getattr(front, "underlying", None)
            )
            pairs.append(self._live_vis(m, chain, now, base, own_tick))
        vi, m1 = self._combine(*pairs)
        value: tuple[float, float] = (float(vi[0]), float(m1[0]))
        self._live = {
            k: v for k, v in self._live.items() if monotonic() - v[0] < LIVE_SECONDS
        }
        self._live[base] = (monotonic(), value)
        return value

    # ------------------------------------------------------------------
    @staticmethod
    def _combine(first: tuple, second: tuple) -> tuple[np.ndarray, np.ndarray]:
        """1限月・2限月のVIから、日経VI（30日に補間）と VI 1限月 の移動分を出す。"""
        t1, moved1, base1 = first
        t2, moved2, base2 = second
        t30: float = 30 / ANNUAL_DAYS
        # 分散×残存 で直線に補間。1限月が30日より長いときは1限月だけ
        w1 = np.clip((t2 - t30) / (t2 - t1), 0.0, 1.0)
        target = np.maximum(t1, t30)
        moved, base = (
            np.sqrt((w1 * t1 * v1 ** 2 + (1 - w1) * t2 * v2 ** 2) / target)
            for v1, v2 in ((moved1, moved2), (base1, base2))
        )
        return moved - base, moved1 - base1

    @staticmethod
    def _years(month: str, times: list[datetime]) -> np.ndarray:
        # 残存はIVの逆算（calculate_days_to_expiry）と同じ数え方
        expiry: datetime = last_trade_day(month)
        return np.array([
            max((expiry - t).total_seconds() / 86400 + 1, 1 / 24) / ANNUAL_DAYS
            for t in times
        ])

    def _data(self, month: str, start: datetime) -> _MonthData:
        """start の MARGIN 前から後ろを読んだデータ。"""
        start -= MARGIN
        data: _MonthData | None = self._months.get(month)
        if data is None:
            data = self._months[month] = _MonthData(month)
        data.load(start)
        return data

    def _base_forward(
        self, month: str, base: datetime, start: datetime, depth: int = 0
    ) -> float:
        """基準の時点の、その限月の先物価格。

        基準の時点でその限月に足が無い（満期の後、または記録を始める前）なら、
        隣の限月の価格に、両方の足がある時点の価格の比を掛けて代える。
        """
        data: _MonthData = self._data(month, start)
        price: float = data.close_at(base)
        if not np.isnan(price) or not data.fut_dts or depth >= 6:
            return price
        before: bool = base < data.fut_dts[0]
        link: datetime = data.fut_dts[0] if before else data.fut_dts[-1]
        other: str = shift_month(month, -1 if before else 1)
        other_link: float = self._data(other, start).close_at(link)
        return (
            self._base_forward(other, base, start, depth + 1)
            * data.closes[link] / other_link
        )

    @staticmethod
    def _otm(table: pd.DataFrame, base_forward: float) -> tuple[np.ndarray, np.ndarray]:
        """基準の先物より下はプット、上はコール（OTM側）の列だけを行使価格順に。"""
        columns = sorted(
            (c for c in table.columns if (c[0] == "P") == (c[1] <= base_forward)),
            key=lambda c: c[1],
        )
        return (
            np.array([k for _cp, k in columns], dtype=float),
            table[columns].to_numpy(dtype=float),
        )

    def _month_vis(
        self, month: str, times: list[datetime], base: datetime, start: datetime
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """1限月ぶんの (残存（年）, その時刻の先物でのVI, 基準の先物でのVI)。"""
        years: np.ndarray = self._years(month, times)
        nan = np.full(len(times), np.nan)
        base_forward: float = self._base_forward(month, base, start)
        data: _MonthData = self._data(month, start)
        if np.isnan(base_forward) or not data.iv_dts:
            return years, nan, nan

        strikes, table = self._otm(data.table, base_forward)
        if len(strikes) < 2:
            return years, nan, nan
        # 足の終わりより前に始まった最後の15分足。まだ記録の無い時刻は NaN
        rows = np.array([bisect.bisect_left(data.iv_dts, t) - 1 for t in times])
        ivs = np.where((rows >= 0)[:, None], table[np.maximum(rows, 0)], np.nan)
        forwards = np.array([data.close_before(t) for t in times])
        return (years, *smile_vi_pair(strikes, ivs, forwards, base_forward, years))

    def _chain(self, month: str):
        for portfolio in self.option_engine.portfolios.values():
            for symbol, chain in portfolio.chains.items():
                if symbol.split(".")[0] == f"nk-{month}":
                    return chain
        return None

    def _live_vis(
        self, month: str, chain, now: datetime, base: datetime, own_tick: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """_month_vis の、今の1点ぶん。気配の無い行使価格はDBの最後のIVで補う。"""
        years: np.ndarray = self._years(month, [now])
        nan = np.full(1, np.nan)
        base_forward: float = self._base_forward(month, base, base)
        data: _MonthData = self._data(month, base)
        row: dict[tuple[str, int], float] = (
            data.table.iloc[-1].to_dict() if data.iv_dts else {}
        )
        forward: float = data.close_before(now)
        if chain is not None:
            for cp, options in (("C", chain.calls), ("P", chain.puts)):
                for option in options.values():
                    if option.mid_impv:
                        row[(cp, int(option.strike_price))] = option.mid_impv
            tick = getattr(getattr(chain, "underlying", None), "tick", None)
            if own_tick and tick is not None and tick.last_price:
                forward = tick.last_price
        if np.isnan(base_forward) or not row:
            return years, nan, nan
        strikes, ivs = self._otm(pd.DataFrame([row]), base_forward)
        if len(strikes) < 2:
            return years, nan, nan
        return (
            years, *smile_vi_pair(strikes, ivs, np.array([forward]), base_forward, years)
        )
