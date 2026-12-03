"""
Entrenador Walk-Forward Purged CV con Target 1:1 de salida real (Trailing Stop),
features ortogonales, HMM Forward-only con persistencia, Regresión Logística L2 vs
LightGBM regularizado, y Dissimilarity Index (DI) estilo FreqAI.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass

import ccxt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import brier_score_loss, roc_auc_score

from backtest import BacktestTrade, fetch_historical_ohlcv, simulate_symbol_trades
from strategy import MetaFilter, MetaModelKind, SignalEngine, parse_timeframe_to_timedelta


@dataclass
class LabeledEvent:
    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    label: int
    net_pnl_pct: float
    r_multiple: float
    features: pd.Series


def build_aligned_events(
    symbols: list[str],
    d_ltf: dict[str, pd.DataFrame],
    d_htf: dict[str, pd.DataFrame],
    engine: SignalEngine,
    max_hold_bars: int,
    cooldown_bars: int,
    trail_atr_mult: float,
    fee_per_side: float = 0.0002,
) -> list[LabeledEvent]:
    """
    Genera eventos con etiqueta 1:1 usando `simulate_symbol_trades` (misma salida real)
    y features ortogonales estrictamente causales en el timestamp de entrada.
    """
    btc_df = d_ltf.get("BTC/USDT")
    btc_htf_df = d_htf.get("BTC/USDT")
    events: list[LabeledEvent] = []

    for sym in symbols:
        df = d_ltf.get(sym)
        htf_df = d_htf.get(sym)
        if df is None or len(df) < 250:
            continue

        trades = simulate_symbol_trades(
            sym,
            df,
            htf_df,
            engine,
            max_hold_bars=max_hold_bars,
            btc_df=btc_df,
            btc_htf_df=btc_htf_df,
            fee_per_side=fee_per_side,
            slippage_per_side=0.0001,
            cooldown_bars=cooldown_bars,
            use_breakeven=True,
            be_trigger_atr=1.0,
            use_trailing_stop=True,
            trail_atr_mult=trail_atr_mult,
        )
        feats_df = MetaFilter.build_causal_features(
            df,
            htf_df=htf_df,
            btc_df=btc_df,
            symbol=sym,
            ltf_timeframe=engine.timeframe,
            htf_timeframe=engine.htf_timeframe,
        )

        for tr in trades:
            if tr.entry_time not in feats_df.index:
                continue
            f_row = feats_df.loc[tr.entry_time]
            if f_row.isna().any():
                continue
            events.append(
                LabeledEvent(
                    symbol=sym,
                    entry_time=tr.entry_time,
                    exit_time=tr.exit_time,
                    label=1 if tr.net_pnl_pct > 0.0 else 0,
                    net_pnl_pct=tr.net_pnl_pct,
                    r_multiple=tr.r_multiple,
                    features=f_row,
                )
            )

    events.sort(key=lambda e: e.entry_time)
    return events


def evaluate_purged_walk_forward(
    events: list[LabeledEvent],
    model_type: MetaModelKind,
    n_folds: int = 4,
    embargo_minutes: int = 55,
    prob_threshold: float = 0.52,
    di_threshold: float = 2.5,
) -> dict[str, float]:
    """
    Purged Walk-Forward CV estilo meta-labeling-harness / AFML:
    purga eventos de entrenamiento cuyo `exit_time >= test_start` o dentro del embargo.
    """
    n = len(events)
    if n < 60:
        return {"auc": 0.5, "brier": 0.25, "base_wr": 0.0, "filt_wr": 0.0, "pf_base": 0.0, "pf_filt": 0.0, "cov": 0.0}

    edges = [int(n * k / (n_folds + 1)) for k in range(n_folds + 2)]
    embargo_td = pd.Timedelta(minutes=embargo_minutes)

    oos_y: list[int] = []
    oos_p: list[float] = []
    oos_ood: list[bool] = []
    oos_pnl: list[float] = []

    for k in range(1, n_folds + 1):
        test_ev = events[edges[k] : edges[k + 1]]
        train_raw = events[: edges[k]]
        if not test_ev or not train_raw:
            continue

        test_start = test_ev[0].entry_time
        train_purged = [
            e for e in train_raw
            if e.exit_time < test_start and e.entry_time < (test_start - embargo_td)
        ]
        if len(train_purged) < 40:
            continue

        X_tr = pd.DataFrame([e.features for e in train_purged]).reset_index(drop=True)
        y_tr = pd.Series([e.label for e in train_purged], dtype=int)
        if y_tr.nunique() < 2:
            continue

        mf = MetaFilter(
            prob_threshold=prob_threshold,
            di_threshold=di_threshold,
            hmm_persistence_bars=3,
            model_type=model_type,
            random_state=42,
        )
        mf.fit_features(X_tr, y_tr)

        # Inferencia estricta en test usando parámetros congelados del fold de entrenamiento
        X_te = pd.DataFrame([e.features for e in test_ev]).reset_index(drop=True)
        hmm_in = X_te[["log_ret", "realized_vol_20", "atr_pct"]].to_numpy()
        hmm_sc = (hmm_in - mf._hmm_mean) / mf._hmm_std  # type: ignore[operator]
        high_vol_prob, _ = mf._compute_hmm_state_probs(hmm_sc)

        X_clf = X_te[list(MetaFilter.ORTHOGONAL_COLS)].copy()
        X_clf["hmm_high_vol_prob"] = high_vol_prob
        X_clf_sc = np.clip(mf.scaler.transform(X_clf.to_numpy()), -8.0, 8.0)

        probs = mf.classifier.predict_proba(X_clf_sc)[:, 1]
        dis = mf._compute_di_values(X_clf_sc)
        oods = dis > di_threshold

        for ev, pr, od in zip(test_ev, probs, oods):
            oos_y.append(ev.label)
            oos_p.append(float(pr))
            oos_ood.append(bool(od))
            oos_pnl.append(ev.net_pnl_pct)

    if len(set(oos_y)) < 2:
        return {"auc": 0.5, "brier": 0.25, "base_wr": 0.0, "filt_wr": 0.0, "pf_base": 0.0, "pf_filt": 0.0, "cov": 0.0}

    y_arr = np.array(oos_y)
    p_arr = np.array(oos_p)
    pnl_arr = np.array(oos_pnl)
    take = (p_arr >= prob_threshold) & (~np.array(oos_ood))

    def _pf(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return 0.0
        gw = float(arr[arr > 0].sum())
        gl = float(abs(arr[arr < 0].sum()))
        return (gw / gl) if gl > 1e-12 else (99.0 if gw > 0 else 0.0)

    return {
        "n_oos": float(len(y_arr)),
        "auc": float(roc_auc_score(y_arr, p_arr)),
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "base_wr": float(100.0 * y_arr.mean()),
        "filt_wr": float(100.0 * y_arr[take].mean()) if take.any() else 0.0,
        "pf_base": _pf(pnl_arr),
        "pf_filt": _pf(pnl_arr[take]),
        "cov": float(100.0 * take.mean()),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Entrena MetaFilter (LogReg L2 vs LightGBM) con Purged WF-CV.")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--timeframe", type=str, default=os.getenv("TIMEFRAME", "5m"))
    parser.add_argument("--htf", type=str, default=os.getenv("HTF_TIMEFRAME", "1h"))
    parser.add_argument("--output", type=str, default=os.getenv("META_MODEL_PATH", "meta_filter.joblib"))
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in os.getenv("SYMBOLS", "BTC/USDT,BNB/USDT,ETH/USDT,XRP/USDT").split(",") if s.strip()]
    max_hold_min = int(os.getenv("MAX_HOLD_MINUTES", "45"))
    tf_min = parse_timeframe_to_timedelta(args.timeframe).total_seconds() / 60.0
    max_hold_bars = max(1, math.ceil(max_hold_min / tf_min))
    cooldown_bars = max(1, math.ceil(int(os.getenv("COOLDOWN_MINUTES", "30")) / tf_min))
    trail_mult = float(os.getenv("TRAIL_ATR_MULT", "0.8"))

    engine = SignalEngine(
        strategy=os.getenv("STRATEGY", "momentum_breakout"),  # type: ignore[arg-type]
        breakout_period=int(os.getenv("BREAKOUT_PERIOD", "20")),
        atr_sl_mult=float(os.getenv("ATR_SL_MULT", "1.5")),
        atr_tp_mult=float(os.getenv("ATR_TP_MULT", "2.5")),
        max_hold_minutes=max_hold_min,
        min_atr_pct=float(os.getenv("MIN_ATR_PCT", "0.0025")),
        use_mtf_filter=os.getenv("USE_MTF_FILTER", "true").strip().lower() in ("1", "true", "yes"),
        strict_mtf=True,
        use_vwap_filter=True,
        use_btc_filter=True,
        session_utc_hours=(int(os.getenv("SESSION_START_UTC", "7")), int(os.getenv("SESSION_END_UTC", "21"))),
        timeframe=args.timeframe,
        htf_timeframe=args.htf,
        use_meta_filter=False,
    )

    exchange = ccxt.binance({"enableRateLimit": True})
    all_syms = list(dict.fromkeys(symbols + ["BTC/USDT"]))
    d_ltf: dict[str, pd.DataFrame] = {}
    d_htf: dict[str, pd.DataFrame] = {}

    print(f"Descargando histórico ({args.days}d, {args.timeframe} + {args.htf}) para {len(all_syms)} pares...")
    for sym in all_syms:
        d_ltf[sym] = fetch_historical_ohlcv(exchange, sym, args.timeframe, days=args.days)
        d_htf[sym] = fetch_historical_ohlcv(exchange, sym, args.htf, days=args.days + 10)

    events = build_aligned_events(
        symbols, d_ltf, d_htf, engine,
        max_hold_bars=max_hold_bars,
        cooldown_bars=cooldown_bars,
        trail_atr_mult=trail_mult,
    )
    print(f"Eventos alineados 1:1 con salida real: {len(events)} señales.")

    results: dict[MetaModelKind, dict[str, float]] = {}
    for mtype in ("logreg", "lgbm"):
        res = evaluate_purged_walk_forward(events, model_type=mtype, n_folds=4, embargo_minutes=max_hold_min + 10)
        results[mtype] = res  # type: ignore[index]
        print(
            f"  [{mtype:6s}] OOS N={int(res.get('n_oos', 0))} | ROC-AUC={res['auc']:.3f} | Brier={res['brier']:.3f} | "
            f"Base WR={res['base_wr']:.1f}% (PF={res['pf_base']:.2f}) -> Filt WR={res['filt_wr']:.1f}% "
            f"(PF={res['pf_filt']:.2f}, Cov={res['cov']:.1f}%)"
        )

    best_type: MetaModelKind = "logreg" if results["logreg"]["auc"] >= results["lgbm"]["auc"] else "lgbm"
    best_res = results[best_type]

    X_all = pd.DataFrame([e.features for e in events]).reset_index(drop=True)
    y_all = pd.Series([e.label for e in events], dtype=int)
    final_meta = MetaFilter(prob_threshold=0.52, di_threshold=2.5, hmm_persistence_bars=3, model_type=best_type)
    final_meta.fit_features(X_all, y_all)
    out_path = final_meta.save(args.output)

    print(f"\nModelo ganador ({best_type}) guardado en: {out_path}")
    if best_res["auc"] >= 0.55 and best_res["pf_filt"] > best_res["pf_base"]:
        print("-> Compuerta SUPERADA: ROC-AUC >= 0.55 y mejora Profit Factor OOS.")
    else:
        print("-> Compuerta NO superada (ROC-AUC < 0.55 o no mejora PF). Mantener USE_META_FILTER=false.")


if __name__ == "__main__":
    main()
