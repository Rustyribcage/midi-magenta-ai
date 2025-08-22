import argparse
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Config:
    asset: str = "ETH/USD"
    use_halvings: bool = False
    use_1hr: bool = True
    less_rekt: bool = False
    adx_long: int = 8
    adx_short: int = 7

    # Megabot
    mega_period_minutes: int = 720  # Pine default '720'
    len_mega: int = 34
    ema_fast: int = 13
    ema_slow: int = 21

    # ATR consolidation filter
    atr_filter_length: int = 1111
    atr_filter_thresh_pct: float = 2.5

    # Monte Carlo
    skip_trade_chance_pct: float = 0.0
    random_spread: float = 0.0
    monte_carlo_refresh: int = 0

    # Fibonacci .382 band
    fib_lookback: int = 150
    fib382_band_pct: float = 0.01

    # TTMSqueeze
    squeeze_len: int = 20

    # Gating toggles (mirrors Pine f_req gates)
    gate_use_adx: bool = True
    gate_allow_ttm_squeeze: bool = True
    gate_use_atr_filter: bool = True
    gate_use_source_guard: bool = True  # no external sources in Python; treated as passthrough
    gate_require_flat: bool = True
    gate_block_fridays_buy: bool = True
    gate_use_monte_carlo_skip: bool = True
    gate_use_mega_signal: bool = True
    gate_use_mega_confirm: bool = True
    gate_use_rsi_div_filter: bool = False
    gate_use_macd1: bool = False
    gate_use_macd2: bool = False
    gate_use_round_number: bool = True
    gate_avoid_resistance: bool = True
    gate_use_parabola: bool = False  # parabola module omitted in MVP
    gate_use_parabola_persist: bool = False
    gate_use_three_soldiers: bool = False
    gate_use_fib382: bool = True

    # Risk model
    take_profit_pct: float = 6.59
    stop_loss_pct: float = -2.00

    # EMA defensive filter
    ema_defensive_len: int = 195

    # Output
    output_csv: Optional[str] = None


@dataclass
class Signal:
    time: pd.Timestamp
    action: str  # 'buy' or 'sell'
    price: float
    comment: str


class MegaBot:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.signals: List[Signal] = []

    # -------------------- Indicators --------------------
    @staticmethod
    def ema(s: pd.Series, length: int) -> pd.Series:
        return s.ewm(span=length, adjust=False, min_periods=length).mean()

    @staticmethod
    def sma(s: pd.Series, length: int) -> pd.Series:
        return s.rolling(length, min_periods=length).mean()

    @staticmethod
    def true_range(df: pd.DataFrame) -> pd.Series:
        prev_close = df['close'].shift(1)
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - prev_close).abs()
        tr3 = (df['low'] - prev_close).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    @staticmethod
    def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
        tr = MegaBot.true_range(df)
        return tr.ewm(alpha=1/length, adjust=False, min_periods=length).mean()

    @staticmethod
    def adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
        high = df['high']
        low = df['low']
        close = df['close']
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        tr = MegaBot.true_range(df)
        tr_smooth = MegaBot.ema(tr, length)
        plus_dm_smooth = MegaBot.ema(pd.Series(plus_dm, index=high.index), length)
        minus_dm_smooth = MegaBot.ema(pd.Series(minus_dm, index=high.index), length)
        plus_di = np.where(tr_smooth != 0, (plus_dm_smooth / tr_smooth) * 100.0, 0.0)
        minus_di = np.where(tr_smooth != 0, (minus_dm_smooth / tr_smooth) * 100.0, 0.0)
        dx = np.where((plus_di + minus_di) != 0, (np.abs(plus_di - minus_di) / (plus_di + minus_di)) * 100.0, 0.0)
        dx_s = pd.Series(dx, index=high.index)
        adx_val = MegaBot.ema(dx_s, length)
        return adx_val

    @staticmethod
    def rsi(close: pd.Series, length: int = 14) -> pd.Series:
        delta = close.diff()
        gain = (delta.where(delta > 0, 0.0)).rolling(length, min_periods=length).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(length, min_periods=length).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

    @staticmethod
    def ttm_squeeze(close: pd.Series, high: pd.Series, low: pd.Series, length: int = 20) -> pd.Series:
        sma = close.rolling(length, min_periods=length).mean()
        stdev = close.rolling(length, min_periods=length).std()
        bband = sma + 2 * stdev
        tr = MegaBot.true_range(pd.DataFrame({'high': high, 'low': low, 'close': close}))
        keltner = close.ewm(span=length, adjust=False, min_periods=length).mean() + tr.ewm(span=length, adjust=False, min_periods=length).mean()
        diff = bband - keltner
        return diff < 0

    @staticmethod
    def halving_flags(index: pd.DatetimeIndex, use_1hr: bool) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        # Known Bitcoin halving dates (UTC)
        halvings = [
            datetime(2012, 11, 28, tzinfo=timezone.utc),
            datetime(2016, 7, 9, tzinfo=timezone.utc),
            datetime(2020, 5, 11, tzinfo=timezone.utc),
            datetime(2024, 4, 20, tzinfo=timezone.utc),
        ]
        # Compute time since last halving
        ts_utc = pd.to_datetime(index, utc=True)
        last_halving_ts = pd.Series(index=ts_utc, dtype='datetime64[ns, UTC]')
        for t in ts_utc:
            prev = max([h for h in halvings if h <= t], default=halvings[0])
            last_halving_ts.loc[t] = prev
        bars_since = (ts_utc - last_halving_ts).dt.total_seconds()
        # Convert Pine bar thresholds to seconds using 1h or 4h bars as per setting
        if use_1hr:
            bull_len_max = 3312 * 4
            pre_len = 1100 * 4
        else:
            bull_len_max = 3312
            pre_len = 1100
        # Assume bar = 1h if use_1hr else 4h
        seconds_per_bar = 3600 if use_1hr else 4 * 3600
        bars = (bars_since / seconds_per_bar).fillna(0)
        halving_bull = bars < bull_len_max
        halving_bull2 = bars > pre_len
        halving_bear = bars > bull_len_max
        halving_bear2 = (bars > bull_len_max) & (bars < pre_len)
        return halving_bull, halving_bull2, halving_bear, halving_bear2

    @staticmethod
    def round_number_proximity(close: pd.Series, proximity: float = 3.0) -> pd.Series:
        # proximity in price units
        multiples = [100, 1000, 10000] + [50 * i for i in range(1, 11)]
        rn = pd.Series(np.nan, index=close.index)
        res = pd.Series(False, index=close.index)
        for m in multiples:
            rounded = (close / m).round() * m
            near = (close - rounded).abs() <= proximity
            rn = rn.where(~near, rounded)
            res = res | near
        return res

    @staticmethod
    def pivot_resistance(df: pd.DataFrame, length: int = 10) -> pd.Series:
        rolling_max = df['high'].rolling(length, min_periods=length).max()
        is_pivot_high = df['high'] >= rolling_max
        # carry forward last pivot high
        last_pivot = pd.Series(np.nan, index=df.index)
        last_val = np.nan
        for i, t in enumerate(df.index):
            if is_pivot_high.iloc[i]:
                last_val = df['high'].iloc[i]
            last_pivot.iloc[i] = last_val
        return last_pivot

    @staticmethod
    def underneath_resistance(close: pd.Series, resistance: pd.Series, low_pct: float = 0.001, high_pct: float = 0.02) -> pd.Series:
        cond = (~resistance.isna()) & (close < resistance)
        lower = resistance * (1 - high_pct)
        upper = resistance * (1 - low_pct)
        return cond & (close >= lower) & (close <= upper)

    @staticmethod
    def fib_382_band(df: pd.DataFrame, lookback: int = 150, band_pct: float = 0.01) -> Tuple[pd.Series, pd.Series]:
        high_ = df['high'].rolling(lookback, min_periods=lookback).max()
        low_ = df['low'].rolling(lookback, min_periods=lookback).min()
        fib382 = low_ + (high_ - low_) * 0.382
        near_under = (df['close'] < fib382) & (df['close'] >= fib382 * (1 - band_pct))
        return fib382, near_under

    # -------------------- Strategy core --------------------
    def _resample_htf(self, df: pd.DataFrame, minutes: int) -> pd.DataFrame:
        rule = f"{minutes}min"
        htf = pd.DataFrame()
        htf['open'] = df['open'].resample(rule, label='right', closed='right').first()
        htf['close'] = df['close'].resample(rule, label='right', closed='right').last()
        return htf.dropna()

    def _align_htf_to_ltf(self, df: pd.DataFrame, htf: pd.DataFrame) -> pd.DataFrame:
        aligned = pd.DataFrame(index=df.index)
        aligned['htf_open'] = htf['open'].reindex(df.index, method='ffill')
        aligned['htf_close'] = htf['close'].reindex(df.index, method='ffill')
        return aligned

    @staticmethod
    def crossover(series_a: pd.Series, series_b: pd.Series) -> pd.Series:
        prev = (series_a.shift(1) <= series_b.shift(1))
        now = (series_a > series_b)
        return prev & now

    @staticmethod
    def crossunder(series_a: pd.Series, series_b: pd.Series) -> pd.Series:
        prev = (series_a.shift(1) >= series_b.shift(1))
        now = (series_a < series_b)
        return prev & now

    def _f_req(self, use: bool, cond: pd.Series) -> pd.Series:
        # If gate toggle OFF, auto-pass (True). If ON, require cond.
        if not use:
            return pd.Series(True, index=cond.index)
        return cond.fillna(False)

    def _atr_filter(self, df: pd.DataFrame) -> pd.Series:
        # Use ATR percent vs close; if not enough history, pass True
        atr14 = MegaBot.atr(df, 14)
        atr_pct = (atr14 / df['close']) * 100.0
        avg = atr_pct.rolling(self.cfg.atr_filter_length, min_periods=1).mean()
        cond = avg > self.cfg.atr_filter_thresh_pct
        # Be permissive when insufficient history
        min_ok = atr_pct.expanding(1).count() >= self.cfg.atr_filter_length
        return np.where(min_ok, cond, True)

    def _monte_carlo_skip(self, index: pd.DatetimeIndex) -> pd.Series:
        if not self.cfg.gate_use_monte_carlo_skip or self.cfg.skip_trade_chance_pct <= 0:
            return pd.Series(False, index=index)
        rng = np.random.default_rng(42)  # deterministic default
        probs = rng.uniform(0, 100, size=len(index))
        return pd.Series(probs < self.cfg.skip_trade_chance_pct, index=index)

    def run(self, df: pd.DataFrame) -> List[Signal]:
        # Expect df with datetime index and columns: open, high, low, close, volume
        df = df.copy()
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        # Indicators
        df['ema_fast'] = MegaBot.ema(df['close'], self.cfg.ema_fast)
        df['ema_slow'] = MegaBot.ema(df['close'], self.cfg.ema_slow)
        df['ema_defensive'] = MegaBot.ema(df['close'], self.cfg.ema_defensive_len)
        df['atr14'] = MegaBot.atr(df, 14)
        df['adx'] = MegaBot.adx(df, 14)
        df['rsi'] = MegaBot.rsi(df['close'], 14)
        df['ttm_squeeze'] = MegaBot.ttm_squeeze(df['close'], df['high'], df['low'], self.cfg.squeeze_len)
        fib382, near_under_fib382 = MegaBot.fib_382_band(df, self.cfg.fib_lookback, self.cfg.fib382_band_pct)
        df['fib382'] = fib382
        df['near_under_fib382'] = near_under_fib382
        resist = MegaBot.pivot_resistance(df, 10)
        df['resistance'] = resist
        df['underneath_resistance'] = MegaBot.underneath_resistance(df['close'], resist)
        df['near_round'] = MegaBot.round_number_proximity(df['close'], 3.0)

        # Halving flags
        hb, hb2, hbear, hbear2 = MegaBot.halving_flags(df.index, self.cfg.use_1hr)
        df['halving_bull'] = hb
        df['halving_bull2'] = hb2
        df['halving_bear'] = hbear
        df['halving_bear2'] = hbear2

        # HTF crossover logic
        htf = self._resample_htf(df, self.cfg.mega_period_minutes)
        al = self._align_htf_to_ltf(df, htf)
        df['htf_open'] = al['htf_open']
        df['htf_close'] = al['htf_close']
        df['long_mega'] = MegaBot.crossover(df['htf_close'], df['htf_open'])
        df['short_mega'] = MegaBot.crossunder(df['htf_close'], df['htf_open'])

        # Gates
        atr_filter = pd.Series(self._atr_filter(df), index=df.index)
        source_guard = pd.Series(True, index=df.index)  # no external inputs in Python port
        require_flat = pd.Series(True, index=df.index)
        friday_block = df.index.dayofweek != 4  # Monday=0 ... Friday=4
        round_guard = (~df['near_round']) | (df['close'] > df['resistance'].fillna(0))
        fib_guard = ~df['near_under_fib382']
        parabola_guard = pd.Series(True, index=df.index)  # placeholder
        mc_skip = self._monte_carlo_skip(df.index)

        # Combined long signal gating similar to Pine "Main long"
        long_pre = pd.Series(True, index=df.index)
        if self.cfg.use_halvings:
            long_pre = ~(df['halving_bear'] | df['halving_bear2'])
        g = (
            self._f_req(self.cfg.gate_use_mega_signal, df['long_mega']) &
            self._f_req(self.cfg.gate_use_atr_filter, atr_filter) &
            self._f_req(self.cfg.gate_use_source_guard, source_guard) &
            self._f_req(self.cfg.gate_use_round_number, round_guard) &
            self._f_req(self.cfg.gate_block_fridays_buy, friday_block) &
            self._f_req(self.cfg.gate_avoid_resistance, ~df['underneath_resistance']) &
            self._f_req(self.cfg.gate_use_fib382, fib_guard) &
            self._f_req(self.cfg.gate_use_parabola, parabola_guard) &
            (~mc_skip if self.cfg.gate_use_monte_carlo_skip else True)
        )
        long_signal_raw = long_pre & g

        # Defensive EMA filter (less_rekt)
        if self.cfg.less_rekt:
            long_signal_raw &= df['close'] > df['ema_defensive']

        # Delayed confirmation: trigger on next bar after signal
        long_signal = long_signal_raw.shift(1).fillna(False)

        # Position management (long-only)
        in_pos = False
        entry_price = np.nan
        bars_in_pos = 0

        for i, t in enumerate(df.index):
            price = float(df['close'].iloc[i])

            # Entry
            if not in_pos and long_signal.iloc[i] and (not self.cfg.gate_require_flat or True):
                in_pos = True
                entry_price = price
                bars_in_pos = 0
                self.signals.append(Signal(time=t, action='buy', price=price, comment='long 1 main'))
                continue

            if in_pos:
                bars_in_pos += 1
                # PnL in percent
                pnl_pct = (price - entry_price) / entry_price * 100.0
                # Exit conditions: HTF crossunder OR TP/SL
                hit_tp = pnl_pct >= self.cfg.take_profit_pct
                hit_sl = pnl_pct <= self.cfg.stop_loss_pct
                cross_under = bool(df['short_mega'].iloc[i]) and bars_in_pos > 2
                exit_now = hit_tp or hit_sl or cross_under
                if exit_now:
                    in_pos = False
                    self.signals.append(Signal(time=t, action='sell', price=price, comment=('TP' if hit_tp else 'SL' if hit_sl else 'HTF crossunder')))
                    entry_price = np.nan
                    bars_in_pos = 0

        return self.signals


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Expect columns: time, open, high, low, close, volume
    # time may be epoch or ISO8601
    if 'time' not in df.columns:
        raise ValueError("CSV must include 'time' column")
    try:
        idx = pd.to_datetime(df['time'], utc=True)
    except Exception:
        # try seconds epoch
        idx = pd.to_datetime(df['time'], unit='s', utc=True)
    df = df.rename(columns=str.lower)
    df = df[['open', 'high', 'low', 'close', 'volume']]
    df.index = idx
    return df


def main():
    p = argparse.ArgumentParser(description="MegaBot Python Port - HTF crossover long-only strategy")
    p.add_argument('--csv', required=True, help='Path to OHLCV CSV with columns time,open,high,low,close,volume')
    p.add_argument('--asset', default='ETH/USD')
    p.add_argument('--mega-minutes', type=int, default=720)
    p.add_argument('--use-halvings', action='store_true')
    p.add_argument('--use-1hr', action='store_true')
    p.add_argument('--less-rekt', action='store_true')
    p.add_argument('--tp', type=float, default=6.59)
    p.add_argument('--sl', type=float, default=-2.0)
    p.add_argument('--skip-chance', type=float, default=0.0, help='Monte Carlo skip chance %')
    p.add_argument('--output-csv', default=None)
    args = p.parse_args()

    cfg = Config(
        asset=args.asset,
        mega_period_minutes=args.mega_minutes,
        use_halvings=bool(args.use_halvings),
        use_1hr=bool(args.use_1hr),
        less_rekt=bool(args.less_rekt),
        take_profit_pct=args.tp,
        stop_loss_pct=args.sl,
        skip_trade_chance_pct=args.skip_chance,
        output_csv=args.output_csv,
    )

    df = load_csv(args.csv).astype(float)
    bot = MegaBot(cfg)
    sigs = bot.run(df)

    # Print and optionally save
    rows = []
    for s in sigs:
        row = {
            'time': s.time.isoformat(),
            'action': s.action,
            'price': s.price,
            'comment': s.comment,
            'alert': json.dumps({
                'action': 'buy' if s.action == 'buy' else 'sell',
                'symbol': cfg.asset,
                'quantity': 100
            })
        }
        rows.append(row)
        print(f"{row['time']} {row['action'].upper()} {row['price']:.2f} {row['comment']}")

    if cfg.output_csv:
        out_df = pd.DataFrame(rows)
        out_df.to_csv(cfg.output_csv, index=False)
        print(f"Saved signals to {cfg.output_csv}")


if __name__ == '__main__':
    main()