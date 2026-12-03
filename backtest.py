"""
Backtester cuantitativo estrictamente causal con:
- Costos reales de fricción (Taker 0.24% RT vs Maker 0.08% RT).
- Simulación realista de órdenes Limit (para auditar selección adversa y Fill Rate).
- Break-Even y Trailing Stop ajustables.
- Protección BTC multi-timeframe estilo NostalgiaForInfinity.
- Test de significancia estadística por Monte Carlo / Random Entry Bootstrap (estilo Jesse).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import ccxt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from strategy import MetaFilter, SignalEngine, parse_timeframe_to_timedelta


@dataclass
class BacktestTrade:
    symbol: str
    strategy: str
    side: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    reason: str
    net_pnl_pct: float
    r_multiple: float
    hold_minutes: float


def fetch_historical_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    days: int,
) -> pd.DataFrame:
    """Descarga velas históricas paginando vía CCXT sin sesgos de truncamiento."""
    tf_ms = int(parse_timeframe_to_timedelta(timeframe).total_seconds() * 1000)
    now_ms = exchange.milliseconds()
    since_ms = now_ms - days * 86_400_000

    all_rows: list[list[float]] = []
    cursor = since_ms
    while cursor < now_ms - tf_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=1000)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts <= cursor:
            break
        cursor = last_ts + tf_ms
        if len(batch) < 1000:
            break
        time.sleep(max(0.05, exchange.rateLimit / 1000.0))

    if not all_rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
    df = df.astype({"open": float, "high": float, "low": float, "close": float, "volume": float})
    return df.iloc[:-1] if len(df) > 1 else df


def simulate_exit_from_bar(
    enriched: pd.DataFrame,
    entry_idx: int,
    entry_price: float,
    sig_type: str,
    atr: float,
    strat: str,
    atr_sl_mult: float,
    atr_tp_mult: float,
    max_hold_bars: int,
    tf_minutes: float,
    round_trip_cost: float,
    use_breakeven: bool,
    be_trigger_atr: float,
    use_trailing_stop: bool,
    trail_atr_mult: float,
    symbol: str,
) -> tuple[BacktestTrade, int]:
    """Ejecuta la lógica exacta de salida (SL, BE, Trailing, TP, Time-Stop) desde `entry_idx`."""
    n = len(enriched)
    init_sl = entry_price - atr_sl_mult * atr if sig_type == "BUY" else entry_price + atr_sl_mult * atr
    sl = init_sl
    tp = entry_price + atr_tp_mult * atr if sig_type == "BUY" else entry_price - atr_tp_mult * atr
    be_armed = False

    exit_idx = min(n - 1, entry_idx + max_hold_bars)
    exit_price = float(enriched.iloc[exit_idx]["close"])
    reason = "TIMEOUT" if (entry_idx + max_hold_bars) < n else "OPEN"

    for j in range(entry_idx + 1, min(n, entry_idx + max_hold_bars + 1)):
        bar = enriched.iloc[j]
        b_high = float(bar["high"])
        b_low = float(bar["low"])
        b_close = float(bar["close"])

        if sig_type == "BUY":
            be_floor = entry_price * (1.0 + round_trip_cost)
            if b_low <= sl:
                reason = ("TRAIL" if sl > be_floor + 1e-9 else "BE") if be_armed else "SL"
                exit_idx, exit_price = j, sl
                break
            if b_high >= tp:
                exit_idx, exit_price, reason = j, tp, "TP"
                break
            if strat == "mean_reversion" and bar.get("signal_type") == "EXIT":
                if b_close >= entry_price * (1.0 + round_trip_cost * 1.1):
                    exit_idx, exit_price, reason = j, b_close, "EXIT_SMA5"
                    break
            if use_breakeven and b_high >= entry_price + be_trigger_atr * atr:
                trail_sl = (b_high - trail_atr_mult * atr) if use_trailing_stop else be_floor
                cand_sl = max(be_floor, trail_sl)
                if (not be_armed) or (cand_sl > sl):
                    sl = cand_sl
                    be_armed = True
        else:
            be_ceil = entry_price * (1.0 - round_trip_cost)
            if b_high >= sl:
                reason = ("TRAIL" if sl < be_ceil - 1e-9 else "BE") if be_armed else "SL"
                exit_idx, exit_price = j, sl
                break
            if b_low <= tp:
                exit_idx, exit_price, reason = j, tp, "TP"
                break
            if use_breakeven and b_low <= entry_price - be_trigger_atr * atr:
                trail_sl = (b_low + trail_atr_mult * atr) if use_trailing_stop else be_ceil
                cand_sl = min(be_ceil, trail_sl)
                if (not be_armed) or (cand_sl < sl):
                    sl = cand_sl
                    be_armed = True

    raw_ret = ((exit_price - entry_price) / entry_price) if sig_type == "BUY" else ((entry_price - exit_price) / entry_price)
    net_pnl_pct = (raw_ret - round_trip_cost) * 100.0
    risk = abs(entry_price - init_sl)
    r_mult = ((exit_price - entry_price) / risk) if sig_type == "BUY" else ((entry_price - exit_price) / risk)
    r_mult = r_mult if risk > 1e-12 else 0.0

    trade = BacktestTrade(
        symbol=symbol,
        strategy=strat,
        side=sig_type,
        entry_time=enriched.index[entry_idx],
        exit_time=enriched.index[exit_idx],
        entry_price=entry_price,
        exit_price=exit_price,
        reason=reason,
        net_pnl_pct=net_pnl_pct,
        r_multiple=r_mult,
        hold_minutes=(exit_idx - entry_idx) * tf_minutes,
    )
    return trade, exit_idx


def simulate_symbol_trades(
    symbol: str,
    df: pd.DataFrame,
    htf_df: pd.DataFrame | None,
    engine: SignalEngine,
    max_hold_bars: int,
    btc_df: pd.DataFrame | None = None,
    btc_htf_df: pd.DataFrame | None = None,
    fee_per_side: float = 0.001,
    slippage_per_side: float = 0.0002,
    cooldown_bars: int = 6,
    use_breakeven: bool = True,
    be_trigger_atr: float = 1.0,
    use_trailing_stop: bool = False,
    trail_atr_mult: float = 0.8,
    limit_entry: bool = False,
    limit_atr_offset: float = 0.20,
    limit_wait_bars: int = 3,
    return_fill_stats: bool = False,
) -> list[BacktestTrade] | tuple[list[BacktestTrade], dict[str, int]]:
    """Simula trades con soporte para auditoría realista de fills Limit y selección adversa."""
    enriched = engine.compute_indicators(
        df,
        htf_df=htf_df,
        btc_df=btc_df,
        btc_htf_df=btc_htf_df,
        symbol=symbol,
    )
    tf_minutes = parse_timeframe_to_timedelta(engine.timeframe).total_seconds() / 60.0
    round_trip_cost = 2.0 * (fee_per_side + (0.0 if limit_entry else slippage_per_side))

    trades: list[BacktestTrade] = []
    signals_total = 0
    signals_filled = 0
    n = len(enriched)
    i = 0

    while i < n - 1:
        row = enriched.iloc[i]
        sig_type = row["signal_type"]
        atr = float(row["atr_14"]) if pd.notna(row["atr_14"]) else 0.0

        if sig_type not in ("BUY", "SELL") or atr <= 0.0:
            i += 1
            continue

        signals_total += 1
        strat = str(row["signal_strategy"])
        entry_idx = i
        entry_price = float(row["close"])

        if limit_entry:
            limit_px = (
                entry_price - limit_atr_offset * atr
                if sig_type == "BUY"
                else entry_price + limit_atr_offset * atr
            )
            filled_idx: int | None = None
            for k in range(i + 1, min(n, i + limit_wait_bars + 1)):
                bar_k = enriched.iloc[k]
                if sig_type == "BUY" and float(bar_k["low"]) <= limit_px:
                    filled_idx = k
                    break
                if sig_type == "SELL" and float(bar_k["high"]) >= limit_px:
                    filled_idx = k
                    break
            if filled_idx is None:
                i += 1
                continue
            entry_idx = filled_idx
            entry_price = limit_px

        signals_filled += 1
        trade, exit_idx = simulate_exit_from_bar(
            enriched=enriched,
            entry_idx=entry_idx,
            entry_price=entry_price,
            sig_type=sig_type,
            atr=atr,
            strat=strat,
            atr_sl_mult=engine.atr_sl_mult,
            atr_tp_mult=engine.atr_tp_mult,
            max_hold_bars=max_hold_bars,
            tf_minutes=tf_minutes,
            round_trip_cost=round_trip_cost,
            use_breakeven=use_breakeven,
            be_trigger_atr=be_trigger_atr,
            use_trailing_stop=use_trailing_stop,
            trail_atr_mult=trail_atr_mult,
            symbol=symbol,
        )
        trades.append(trade)
        i = exit_idx + cooldown_bars

    if return_fill_stats:
        return trades, {"signals_total": signals_total, "signals_filled": signals_filled}
    return trades


def summarize_trades(trades: list[BacktestTrade]) -> dict[str, float]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "non_loss_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "net_pnl_pct": 0.0,
            "max_dd_pct": 0.0,
            "avg_hold_min": 0.0,
        }

    pnls = np.array([t.net_pnl_pct for t in trades], dtype=float)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    wins = int((pnls > 0.0).sum())
    non_loss = int((pnls >= -0.01).sum())
    gross_win = float(pnls[pnls > 0].sum())
    gross_loss = float(abs(pnls[pnls < 0].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)

    equity = np.cumsum(pnls)
    peaks = np.maximum.accumulate(np.insert(equity, 0, 0.0))[1:]
    max_dd = float(np.max(peaks - equity)) if len(equity) else 0.0

    return {
        "trades": len(trades),
        "win_rate": (wins / len(trades)) * 100.0,
        "non_loss_rate": (non_loss / len(trades)) * 100.0,
        "profit_factor": pf,
        "expectancy_r": float(rs.mean()),
        "net_pnl_pct": float(pnls.sum()),
        "max_dd_pct": max_dd,
        "avg_hold_min": float(np.mean([t.hold_minutes for t in trades])),
    }


def compute_bootstrap_significance(
    observed_trades: list[BacktestTrade],
    symbol_dfs: dict[str, pd.DataFrame],
    engine: SignalEngine,
    max_hold_bars: int,
    round_trip_cost: float,
    be_trigger_atr: float,
    use_trailing_stop: bool,
    trail_atr_mult: float,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Test de significancia estilo Jesse: compara la Expectancy observada contra
    `n_simulations` portafolios de entradas aleatorias (en barras activas de sesión)
    con exactamente la misma frecuencia de trades por símbolo, lado y reglas de salida.
    """
    if not observed_trades:
        return {"p_value": 1.0, "obs_exp_r": 0.0, "rand_mean_exp_r": 0.0, "obs_pnl": 0.0, "rand_mean_pnl": 0.0}

    rng = np.random.default_rng(seed)
    tf_minutes = parse_timeframe_to_timedelta(engine.timeframe).total_seconds() / 60.0

    # Precomputar ATR-14 e índices válidos por símbolo y construir pool de salidas aleatorias
    by_sym_sides: dict[str, list[str]] = {}
    for tr in observed_trades:
        by_sym_sides.setdefault(tr.symbol, []).append(tr.side)

    sym_pools: dict[str, dict[str, np.ndarray]] = {}
    for sym, sides in by_sym_sides.items():
        df = symbol_dfs.get(sym)
        if df is None or len(df) < 250:
            continue
        enriched = engine.compute_indicators(df)
        valid_mask = (enriched["atr_14"].notna()) & (enriched["atr_14"] > 0)
        if engine.session_utc_hours is not None and isinstance(enriched.index, pd.DatetimeIndex):
            h0, h1 = engine.session_utc_hours
            valid_mask &= (enriched.index.hour >= h0) & (enriched.index.hour <= h1)
        cand_indices = np.where(valid_mask & (np.arange(len(enriched)) > 200) & (np.arange(len(enriched)) < len(enriched) - max_hold_bars - 1))[0]
        if len(cand_indices) == 0:
            continue

        # Evaluar pool amplio de salidas aleatorias BUY/SELL para muestreo rápido
        buy_rs, buy_pnls, sell_rs, sell_pnls = [], [], [], []
        sample_idx = rng.choice(cand_indices, size=min(400, len(cand_indices)), replace=False)
        for idx in sample_idx:
            atr = float(enriched.iloc[idx]["atr_14"])
            px = float(enriched.iloc[idx]["close"])
            if "BUY" in sides:
                t_b, _ = simulate_exit_from_bar(
                    enriched, int(idx), px, "BUY", atr, "random",
                    engine.atr_sl_mult, engine.atr_tp_mult, max_hold_bars, tf_minutes,
                    round_trip_cost, True, be_trigger_atr, use_trailing_stop, trail_atr_mult, sym,
                )
                buy_rs.append(t_b.r_multiple)
                buy_pnls.append(t_b.net_pnl_pct)
            if "SELL" in sides:
                t_s, _ = simulate_exit_from_bar(
                    enriched, int(idx), px, "SELL", atr, "random",
                    engine.atr_sl_mult, engine.atr_tp_mult, max_hold_bars, tf_minutes,
                    round_trip_cost, True, be_trigger_atr, use_trailing_stop, trail_atr_mult, sym,
                )
                sell_rs.append(t_s.r_multiple)
                sell_pnls.append(t_s.net_pnl_pct)

        sym_pools[sym] = {
            "buy_r": np.array(buy_rs, dtype=float),
            "buy_p": np.array(buy_pnls, dtype=float),
            "sell_r": np.array(sell_rs, dtype=float),
            "sell_p": np.array(sell_pnls, dtype=float),
        }

    obs_exp_r = float(np.mean([t.r_multiple for t in observed_trades]))
    obs_pnl = float(np.sum([t.net_pnl_pct for t in observed_trades]))

    sim_exps = np.empty(n_simulations, dtype=float)
    sim_pnls = np.empty(n_simulations, dtype=float)

    for s_idx in range(n_simulations):
        rs_acc = []
        pnls_acc = []
        for sym, sides in by_sym_sides.items():
            pool = sym_pools.get(sym)
            if pool is None:
                continue
            n_buy = sum(1 for sd in sides if sd == "BUY")
            n_sell = len(sides) - n_buy
            if n_buy > 0 and len(pool["buy_r"]) > 0:
                picks = rng.integers(0, len(pool["buy_r"]), size=n_buy)
                rs_acc.extend(pool["buy_r"][picks].tolist())
                pnls_acc.extend(pool["buy_p"][picks].tolist())
            if n_sell > 0 and len(pool["sell_r"]) > 0:
                picks = rng.integers(0, len(pool["sell_r"]), size=n_sell)
                rs_acc.extend(pool["sell_r"][picks].tolist())
                pnls_acc.extend(pool["sell_p"][picks].tolist())

        sim_exps[s_idx] = float(np.mean(rs_acc)) if rs_acc else 0.0
        sim_pnls[s_idx] = float(np.sum(pnls_acc)) if pnls_acc else 0.0

    p_val = float(np.mean(sim_exps >= obs_exp_r))
    return {
        "p_value": p_val,
        "obs_exp_r": obs_exp_r,
        "rand_mean_exp_r": float(np.mean(sim_exps)),
        "obs_pnl": obs_pnl,
        "rand_mean_pnl": float(np.mean(sim_pnls)),
    }


def fetch_recent_24h_trades(
    symbols: list[str],
    engine: SignalEngine,
    max_hold_bars: int,
    cooldown_bars: int,
    use_trailing_stop: bool = True,
    trail_atr_mult: float = 0.8,
    fee_per_side: float = 0.0002,
) -> list[BacktestTrade]:
    """Descarga las últimas ~72h de datos y devuelve las señales ocurridas en las últimas 24h."""
    exchange = ccxt.binance({"enableRateLimit": True})
    all_syms = list(dict.fromkeys(symbols + (["BTC/USDT"] if engine.use_btc_filter else [])))

    d_ltf: dict[str, pd.DataFrame] = {}
    d_htf: dict[str, pd.DataFrame] = {}

    for sym in all_syms:
        raw_ltf = exchange.fetch_ohlcv(sym, engine.timeframe, limit=900)
        if raw_ltf:
            df = pd.DataFrame(raw_ltf, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df = df.set_index("timestamp").sort_index().astype(float)
            d_ltf[sym] = df.iloc[:-1] if len(df) > 1 else df

        if engine.use_mtf_filter and engine.htf_timeframe:
            raw_htf = exchange.fetch_ohlcv(sym, engine.htf_timeframe, limit=120)
            if raw_htf:
                hdf = pd.DataFrame(raw_htf, columns=["timestamp", "open", "high", "low", "close", "volume"])
                hdf["timestamp"] = pd.to_datetime(hdf["timestamp"], unit="ms", utc=True)
                hdf = hdf.set_index("timestamp").sort_index().astype(float)
                d_htf[sym] = hdf.iloc[:-1] if len(hdf) > 1 else hdf

    btc_df = d_ltf.get("BTC/USDT")
    btc_htf_df = d_htf.get("BTC/USDT")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)
    recent_trades: list[BacktestTrade] = []

    for sym in symbols:
        df = d_ltf.get(sym)
        if df is None or len(df) < 220:
            continue
        trades = simulate_symbol_trades(
            sym,
            df,
            d_htf.get(sym),
            engine,
            max_hold_bars=max_hold_bars,
            btc_df=btc_df,
            btc_htf_df=btc_htf_df,
            fee_per_side=fee_per_side,
            slippage_per_side=0.0001,
            cooldown_bars=cooldown_bars,
            use_breakeven=True,
            use_trailing_stop=use_trailing_stop,
            trail_atr_mult=trail_atr_mult,
        )
        recent_trades.extend(t for t in trades if t.entry_time >= cutoff)

    recent_trades.sort(key=lambda t: t.entry_time)
    return recent_trades


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Backtester causal + auditoría Limit + Bootstrap Jesse.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--timeframe", type=str, default=os.getenv("TIMEFRAME", "5m"))
    parser.add_argument("--htf", type=str, default=os.getenv("HTF_TIMEFRAME", "1h"))
    parser.add_argument("--strategy", type=str, default=os.getenv("STRATEGY", "momentum_breakout"))
    parser.add_argument("--fee", type=float, default=0.0002, help="Fee por lado (0.0002 Maker / 0.001 Taker)")
    parser.add_argument("--tp-mult", type=float, default=float(os.getenv("ATR_TP_MULT", "2.5")))
    parser.add_argument("--be-trigger", type=float, default=1.0, help="Múltiplo ATR para activar Break-Even")
    parser.add_argument("--trail-mult", type=float, default=float(os.getenv("TRAIL_ATR_MULT", "0.8")))
    parser.add_argument("--min-atr-pct", type=float, default=float(os.getenv("MIN_ATR_PCT", "0.0025")))
    parser.add_argument("--max-hold-min", type=int, default=int(os.getenv("MAX_HOLD_MINUTES", "45")))
    parser.add_argument("--trailing", action="store_true", help="Activa Trailing Stop")
    parser.add_argument("--limit-entry", action="store_true", help="Simula fills reales en Limit (±0.2x ATR)")
    parser.add_argument("--limit-wait", type=int, default=3, help="Velas máx esperando fill del Limit")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Simulaciones Bootstrap (0 para desactivar)")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in os.getenv("SYMBOLS", "BTC/USDT,BNB/USDT,ETH/USDT,XRP/USDT").split(",") if s.strip()]
    tf_min = parse_timeframe_to_timedelta(args.timeframe).total_seconds() / 60.0
    max_hold_bars = max(1, math.ceil(args.max_hold_min / tf_min))
    cooldown_min = int(os.getenv("COOLDOWN_MINUTES", "30"))
    cooldown_bars = max(1, math.ceil(cooldown_min / tf_min))

    use_meta = os.getenv("USE_META_FILTER", "false").strip().lower() in ("1", "true", "yes")
    meta_path = os.getenv("META_MODEL_PATH", "meta_filter.joblib").strip()
    meta_filter = MetaFilter.load_or_fallback(meta_path) if use_meta else MetaFilter()

    sess_start = int(os.getenv("SESSION_START_UTC", "7"))
    sess_end = int(os.getenv("SESSION_END_UTC", "21"))

    engine = SignalEngine(
        strategy=args.strategy,  # type: ignore[arg-type]
        breakout_period=int(os.getenv("BREAKOUT_PERIOD", "20")),
        atr_sl_mult=float(os.getenv("ATR_SL_MULT", "1.5")),
        atr_tp_mult=args.tp_mult,
        max_hold_minutes=args.max_hold_min,
        min_atr_pct=args.min_atr_pct,
        use_mtf_filter=os.getenv("USE_MTF_FILTER", "true").strip().lower() in ("1", "true", "yes"),
        strict_mtf=True,
        use_vwap_filter=True,
        use_btc_filter=True,
        session_utc_hours=(sess_start, sess_end),
        timeframe=args.timeframe,
        htf_timeframe=args.htf,
        use_meta_filter=use_meta,
        meta_filter=meta_filter,
    )

    exchange = ccxt.binance({"enableRateLimit": True})
    btc_df = fetch_historical_ohlcv(exchange, "BTC/USDT", args.timeframe, days=args.days)
    btc_htf_df = fetch_historical_ohlcv(exchange, "BTC/USDT", args.htf, days=args.days + 10)

    symbol_dfs: dict[str, pd.DataFrame] = {}
    all_trades: list[BacktestTrade] = []
    tot_signals = 0
    tot_filled = 0

    slip_side = 0.0 if args.limit_entry else 0.0002
    rt_pct = 2.0 * (args.fee + slip_side) * 100.0
    mode_lbl = f"Limit (±0.2ATR, wait={args.limit_wait})" if args.limit_entry else "Cierre de Vela"
    print(
        f"=== BACKTEST | Entrada={mode_lbl} | TF={args.timeframe} | TP={args.tp_mult}x | "
        f"BE=+{args.be_trigger}x | Trail={args.trail_mult if args.trailing else 'Off'} | Costo={rt_pct:.2f}% RT ==="
    )

    for sym in symbols:
        df = btc_df if sym == "BTC/USDT" else fetch_historical_ohlcv(exchange, sym, args.timeframe, days=args.days)
        htf_df = btc_htf_df if sym == "BTC/USDT" else fetch_historical_ohlcv(exchange, sym, args.htf, days=args.days + 10)
        symbol_dfs[sym] = df
        if len(df) < 220:
            continue

        res = simulate_symbol_trades(
            sym,
            df,
            htf_df,
            engine,
            max_hold_bars=max_hold_bars,
            btc_df=btc_df,
            btc_htf_df=btc_htf_df,
            fee_per_side=args.fee,
            slippage_per_side=0.0002,
            cooldown_bars=cooldown_bars,
            be_trigger_atr=args.be_trigger,
            use_trailing_stop=args.trailing,
            trail_atr_mult=args.trail_mult,
            limit_entry=args.limit_entry,
            limit_wait_bars=args.limit_wait,
            return_fill_stats=True,
        )
        trades, stats = res  # type: ignore[misc]
        tot_signals += stats["signals_total"]
        tot_filled += stats["signals_filled"]
        all_trades.extend(trades)
        s = summarize_trades(trades)
        fill_pct = (100.0 * stats["signals_filled"] / stats["signals_total"]) if stats["signals_total"] else 0.0
        print(
            f"{sym:10s} | Tr:{s['trades']:3d} (Fill:{fill_pct:4.0f}%) | Win:{s['win_rate']:5.1f}% | "
            f"PF:{s['profit_factor']:4.2f} | Exp:{s['expectancy_r']:+5.2f}R | "
            f"PnL:{s['net_pnl_pct']:+6.2f}% | MaxDD:{s['max_dd_pct']:5.2f}% | Hold:{s['avg_hold_min']:4.1f}m"
        )

    all_trades.sort(key=lambda t: t.entry_time)
    total = summarize_trades(all_trades)
    tot_fill = (100.0 * tot_filled / tot_signals) if tot_signals else 0.0
    print("-" * 105)
    print(
        f"{'TOTAL':10s} | Tr:{total['trades']:3d} (Fill:{tot_fill:4.0f}%) | Win:{total['win_rate']:5.1f}% | "
        f"PF:{total['profit_factor']:4.2f} | Exp:{total['expectancy_r']:+5.2f}R | "
        f"PnL:{total['net_pnl_pct']:+6.2f}% | MaxDD:{total['max_dd_pct']:5.2f}% | Hold:{total['avg_hold_min']:4.1f}m"
    )

    if args.bootstrap > 0 and all_trades:
        bs = compute_bootstrap_significance(
            observed_trades=all_trades,
            symbol_dfs=symbol_dfs,
            engine=engine,
            max_hold_bars=max_hold_bars,
            round_trip_cost=2.0 * (args.fee + slip_side),
            be_trigger_atr=args.be_trigger,
            use_trailing_stop=args.trailing,
            trail_atr_mult=args.trail_mult,
            n_simulations=args.bootstrap,
        )
        print(
            f"\n[Bootstrap Jesse N={args.bootstrap}] Obs Exp: {bs['obs_exp_r']:+.3f}R vs Random Mean: {bs['rand_mean_exp_r']:+.3f}R "
            f"| Obs PnL: {bs['obs_pnl']:+.2f}% vs Random Mean: {bs['rand_mean_pnl']:+.2f}% | p-value = {bs['p_value']:.4f}"
        )


if __name__ == "__main__":
    main()
