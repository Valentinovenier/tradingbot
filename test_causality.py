"""
Tests automatizados de causalidad (cero look-ahead bias) por truncamiento.
Cubre:
- SignalEngine (mean_reversion, momentum_breakout, all) + MTF + VWAP + filtro BTC multi-vela/1h.
- MetaFilter: features ortogonales, HMM Forward-only con persistencia de 3 velas,
  Regresión Logística L2 / LightGBM y Dissimilarity Index (DI) estilo FreqAI.
- Simulación realista de Limit fills, Paper Ledger (OBI/spread, Trailing Stop) y resumen 24h.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from backtest import BacktestTrade, simulate_symbol_trades
from database import Database
from notifier import Notifier
from strategy import MetaFilter, SignalEngine, apply_persistence_filter_causal


def make_synthetic_ohlcv(n_bars: int = 500, seed: int = 42, freq: str = "5min") -> pd.DataFrame:
    """Genera un DataFrame OHLCV sintético con tendencia, pullbacks y picos de volumen en sesión."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01 06:00", periods=n_bars, freq=freq, tz="UTC")

    t = np.arange(n_bars, dtype=float)
    drift = 100.0 + 0.12 * t + 3.5 * np.sin(t / 14.0)
    noise = rng.normal(0.0, 0.7, size=n_bars)
    close = np.maximum(10.0, drift + noise)

    if n_bars > 320:
        close[310] = close[309] * 0.94
        close[311] = close[310] * 0.96
        close[312] = close[309] * 1.015

    spread = rng.uniform(0.3, 1.5, size=n_bars)
    high = close + spread
    low = np.maximum(1.0, close - spread)
    open_ = np.roll(close, 1)
    open_[0] = close[0]

    if n_bars > 320:
        open_[312] = close[311]
        low[312] = open_[312] - 0.5
        high[312] = close[312] + 0.2

    volume = rng.uniform(100.0, 300.0, size=n_bars)
    if n_bars > 360:
        volume[360] = 3500.0
        open_[360] = close[359]
        close[360] = np.max(high[335:360]) + 2.0
        low[360] = open_[360] - 0.2
        high[360] = close[360] + 0.2

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def make_synthetic_htf(ltf_df: pd.DataFrame, htf_freq: str = "1h") -> pd.DataFrame:
    return (
        ltf_df.resample(htf_freq, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
    )


def _assert_row_equal(full_row: pd.Series, trunc_row: pd.Series, bar_idx: int) -> None:
    numeric_cols = [
        "rsi_2",
        "sma_5",
        "sma_200",
        "vwap",
        "bb_mid",
        "bb_upper",
        "bb_lower",
        "bb_bandwidth",
        "prev_high_max",
        "prev_low_min",
        "vol_ma_20",
        "rvol_tod",
        "adx_14",
        "atr_14",
        "meta_probability",
        "di_value",
    ]
    for col in numeric_cols:
        v_full = full_row[col]
        v_trunc = trunc_row[col]
        if pd.isna(v_full) and pd.isna(v_trunc):
            continue
        assert np.isclose(v_full, v_trunc, rtol=1e-12, atol=1e-12), (
            f"Look-ahead detectado en barra {bar_idx}, columna '{col}': "
            f"full={v_full} != trunc={v_trunc}"
        )

    for col in (
        "bb_squeeze",
        "vol_spike",
        "mtf_trend",
        "volatility_regime",
        "is_ood",
        "signal_type",
        "signal_strategy",
        "signal_notes",
    ):
        v_full = full_row[col]
        v_trunc = trunc_row[col]
        if pd.isna(v_full) and pd.isna(v_trunc):
            continue
        assert v_full == v_trunc, (
            f"Look-ahead detectado en barra {bar_idx}, columna '{col}': "
            f"full={v_full!r} != trunc={v_trunc!r}"
        )


@pytest.mark.parametrize("strategy_name", ["all", "mean_reversion", "momentum_breakout"])
def test_signal_engine_truncation_causality(strategy_name: str) -> None:
    """Corta LTF + HTF + BTC + BTC_HTF en múltiples barras `i` y verifica identidad exacta en `i`."""
    df = make_synthetic_ohlcv(n_bars=460, seed=7, freq="5min")
    htf_df = make_synthetic_htf(df, htf_freq="1h")
    btc_df = make_synthetic_ohlcv(n_bars=460, seed=55, freq="5min")
    btc_htf_df = make_synthetic_htf(btc_df, htf_freq="1h")

    engine = SignalEngine(
        strategy=strategy_name,
        breakout_period=15,
        atr_sl_mult=1.5,
        atr_tp_mult=2.5,
        timeframe="5m",
        htf_timeframe="1h",
        use_mtf_filter=True,
        strict_mtf=True,
        use_vwap_filter=True,
        use_btc_filter=True,
        session_utc_hours=(7, 21),
        use_meta_filter=False,
    )

    full_enriched = engine.compute_indicators(
        df, htf_df=htf_df, btc_df=btc_df, btc_htf_df=btc_htf_df, symbol="ETH/USDT"
    )
    assert full_enriched["signal_type"].notna().any(), (
        f"El dataset sintético no generó señales para {strategy_name}"
    )

    signal_indices = list(np.where(full_enriched["signal_type"].notna())[0])
    sample_indices = sorted(set(list(range(220, 460, 15)) + signal_indices + [459]))

    for i in sample_indices:
        df_trunc = df.iloc[: i + 1].copy()
        ltf_close_ts = df_trunc.index[-1] + pd.Timedelta(minutes=5)
        htf_trunc = htf_df[(htf_df.index + pd.Timedelta(hours=1)) <= ltf_close_ts].copy()
        btc_trunc = btc_df.iloc[: i + 1].copy()
        btc_htf_trunc = btc_htf_df[(btc_htf_df.index + pd.Timedelta(hours=1)) <= ltf_close_ts].copy()

        trunc_enriched = engine.compute_indicators(
            df_trunc, htf_df=htf_trunc, btc_df=btc_trunc, btc_htf_df=btc_htf_trunc, symbol="ETH/USDT"
        )
        _assert_row_equal(full_enriched.iloc[i], trunc_enriched.iloc[-1], i)

        sig_latest = engine.evaluate_latest(
            df_trunc, htf_df=htf_trunc, btc_df=btc_trunc, btc_htf_df=btc_htf_trunc, symbol="ETH/USDT"
        )
        if pd.isna(full_enriched.iloc[i]["signal_type"]):
            assert sig_latest is None
        else:
            assert sig_latest is not None
            assert sig_latest.signal_type == full_enriched.iloc[i]["signal_type"]
            assert sig_latest.strategy == full_enriched.iloc[i]["signal_strategy"]
            assert sig_latest.volatility_regime == full_enriched.iloc[i]["volatility_regime"]
            assert sig_latest.mtf_trend == full_enriched.iloc[i]["mtf_trend"]


@pytest.mark.parametrize("model_type", ["logreg", "lgbm"])
def test_meta_filter_orthogonal_di_persistence_causality(model_type: str) -> None:
    """
    Verifica causalidad estricta de MetaFilter (features ortogonales, HMM Forward +
    persistencia 3 velas, LogReg/LightGBM y Dissimilarity Index) ante truncamiento.
    """
    df = make_synthetic_ohlcv(n_bars=480, seed=99, freq="5min")
    htf_df = make_synthetic_htf(df, htf_freq="1h")
    btc_df = make_synthetic_ohlcv(n_bars=480, seed=101, freq="5min")

    train_df = df.iloc[:260].copy()
    train_htf = htf_df[(htf_df.index + pd.Timedelta(hours=1)) <= (train_df.index[-1] + pd.Timedelta(minutes=5))]
    train_btc = btc_df.iloc[:260].copy()

    train_feats = MetaFilter.build_causal_features(train_df, htf_df=train_htf, btc_df=train_btc, symbol="ETH/USDT")
    rng = np.random.default_rng(123)
    labels = pd.Series(rng.integers(0, 2, size=len(train_df)), index=train_df.index)

    meta = MetaFilter(prob_threshold=0.40, di_threshold=2.5, hmm_persistence_bars=3, model_type=model_type)
    meta.fit_features(train_feats, labels)
    assert meta.is_fitted

    # Verificar causalidad directa de build_causal_features + predict_causal al truncar
    full_feats = MetaFilter.build_causal_features(df, htf_df=htf_df, btc_df=btc_df, symbol="ETH/USDT")
    engine = SignalEngine(
        strategy="all",
        breakout_period=15,
        use_mtf_filter=True,
        use_btc_filter=True,
        use_meta_filter=True,
        meta_filter=meta,
    )
    full_enriched = engine.compute_indicators(df, htf_df=htf_df, btc_df=btc_df, symbol="ETH/USDT")

    for i in [280, 310, 312, 360, 400, 450, 479]:
        df_trunc = df.iloc[: i + 1].copy()
        ltf_close_ts = df_trunc.index[-1] + pd.Timedelta(minutes=5)
        htf_trunc = htf_df[(htf_df.index + pd.Timedelta(hours=1)) <= ltf_close_ts].copy()
        btc_trunc = btc_df.iloc[: i + 1].copy()

        trunc_feats = MetaFilter.build_causal_features(df_trunc, htf_df=htf_trunc, btc_df=btc_trunc, symbol="ETH/USDT")
        for col in full_feats.columns:
            vf, vt = full_feats.iloc[i][col], trunc_feats.iloc[-1][col]
            if pd.isna(vf) and pd.isna(vt):
                continue
            assert np.isclose(vf, vt, rtol=1e-12, atol=1e-12), f"Fuga en feature '{col}' barra {i}"

        trunc_enriched = engine.compute_indicators(df_trunc, htf_df=htf_trunc, btc_df=btc_trunc, symbol="ETH/USDT")
        _assert_row_equal(full_enriched.iloc[i], trunc_enriched.iloc[-1], i)


def test_hmm_persistence_filter_causality() -> None:
    """Verifica que el filtro de persistencia de 3 velas es causal y filtra cambios de 1 vela."""
    raw = np.array([False, False, True, False, True, True, True, False, True])
    full_out = apply_persistence_filter_causal(raw, min_bars=3)
    assert full_out[2] == False  # 1 vela True ignorada
    assert full_out[6] == True   # 3 velas True consecutivas confirman cambio

    for i in range(len(raw)):
        trunc_out = apply_persistence_filter_causal(raw[: i + 1], min_bars=3)
        assert trunc_out[-1] == full_out[i]


def test_meta_filter_save_fallback_and_ood(tmp_path) -> None:
    """Verifica persistencia, fallback seguro y detección de outliers con Dissimilarity Index."""
    fallback = MetaFilter.load_or_fallback(tmp_path / "no_existe.joblib")
    assert not fallback.is_fitted

    df = make_synthetic_ohlcv(n_bars=380, seed=11, freq="5min")
    rng = np.random.default_rng(77)
    labels = pd.Series(rng.integers(0, 2, size=len(df)), index=df.index)

    trained = MetaFilter(prob_threshold=0.55, di_threshold=2.0, model_type="logreg").fit(df, labels)
    saved_path = trained.save(tmp_path / "meta_filter.joblib")
    loaded = MetaFilter.load_or_fallback(saved_path)
    assert loaded.is_fitted

    pd.testing.assert_frame_equal(trained.predict_causal(df), loaded.predict_causal(df))

    # Inyectar anomalía extrema OOD en la última vela
    df_ood = df.copy()
    df_ood.iloc[-1, df_ood.columns.get_loc("close")] = df_ood.iloc[-2]["close"] * 1.45
    df_ood.iloc[-1, df_ood.columns.get_loc("high")] = df_ood.iloc[-1]["close"] * 1.05
    pred_ood = loaded.predict_causal(df_ood)
    assert bool(pred_ood.iloc[-1]["is_ood"]) is True
    assert float(pred_ood.iloc[-1]["di_value"]) > 2.0


def test_limit_fill_simulation_and_alert_formatting() -> None:
    """Verifica simulación realista de Limit fills y formato completo con microestructura."""
    df = make_synthetic_ohlcv(n_bars=400, seed=7, freq="5min")
    engine = SignalEngine(
        strategy="momentum_breakout",
        breakout_period=15,
        atr_sl_mult=1.5,
        atr_tp_mult=2.5,
        max_hold_minutes=45,
        use_mtf_filter=False,
        use_btc_filter=False,
    )
    enriched = engine.compute_indicators(df)
    buy_indices = np.where(enriched["signal_type"] == "BUY")[0]
    assert len(buy_indices) > 0

    idx = int(buy_indices[0])
    sig = engine.evaluate_latest(df.iloc[: idx + 1])
    assert sig is not None
    assert sig.stop_loss == pytest.approx(sig.close_price - 1.5 * sig.atr_14)
    assert sig.take_profit == pytest.approx(sig.close_price + 2.5 * sig.atr_14)
    assert sig.limit_entry_price == pytest.approx(sig.close_price - 0.2 * sig.atr_14)

    msg = Notifier.format_telegram_alert(
        "BTC/USDT", "5m", sig, obi_top5=0.35, spread_bps=1.2, best_bid=sig.close_price - 1.0, best_ask=sig.close_price + 1.0
    )
    for expected in ("BTC/USDT", "5m", "Entrada Limit Post-Only (Best Bid)", "OBI Top-5", "1.2 bps", "1.5x ATR-14"):
        assert expected in msg

    trades, stats = simulate_symbol_trades(
        "BTC/USDT", df, None, engine, max_hold_bars=9, limit_entry=True, limit_wait_bars=3, return_fill_stats=True
    )
    assert stats["signals_total"] >= stats["signals_filled"] >= len(trades)


def test_database_cooldown_microstructure_and_trailing_ledger(tmp_path) -> None:
    """Verifica SQLite con OBI/spread, Trailing Stop, resumen diario y reporte 24h."""

    async def _run() -> None:
        db = Database(tmp_path / "test_alerts.db")
        await db.init_db()
        t0 = datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc)

        assert not await db.is_on_cooldown("BTC/USDT", "momentum_breakout", 30, now=t0)
        await db.record_signal(
            {
                "timestamp": "2025-06-01T12:00:00+00:00",
                "symbol": "BTC/USDT",
                "timeframe": "5m",
                "strategy": "momentum_breakout",
                "signal_type": "BUY",
                "close_price": 100000.0,
                "stop_loss": 99400.0,
                "take_profit": 101000.0,
                "atr_14": 400.0,
                "volatility_regime": "Baja Volatilidad",
                "meta_probability": 1.0,
                "obi_top5": 0.42,
                "spread_bps": 1.1,
                "notes": "Test",
            },
            update_cooldown=True,
            now=t0,
        )
        hist = await db.get_recent_history(limit=1)
        assert hist[0]["obi_top5"] == pytest.approx(0.42)
        assert hist[0]["spread_bps"] == pytest.approx(1.1)

        await db.open_virtual_position(
            symbol="BTC/USDT",
            timeframe="5m",
            strategy="momentum_breakout",
            side="BUY",
            entry_price=100000.0,
            stop_loss=99400.0,
            take_profit=101000.0,
            atr_14=400.0,
            opened_at=t0,
            max_hold_minutes=45,
        )
        closed_1 = await db.evaluate_open_positions(
            symbol="BTC/USDT",
            high=100700.0,
            low=99900.0,
            close=100600.0,
            candle_close_time=t0 + timedelta(minutes=5),
            use_trailing_stop=True,
            trail_atr_mult=0.8,
        )
        assert len(closed_1) == 0

        closed_2 = await db.evaluate_open_positions(
            symbol="BTC/USDT",
            high=100650.0,
            low=100300.0,
            close=100350.0,
            candle_close_time=t0 + timedelta(minutes=10),
            use_trailing_stop=True,
            trail_atr_mult=0.8,
        )
        assert len(closed_2) == 1
        assert closed_2[0]["status"] == "CLOSED_TRAIL"
        assert closed_2[0]["pnl_pct"] > 0.0

        summary = await db.get_daily_summary(t0)
        assert summary["signals_count"] == 1
        assert summary["closed_count"] == 1
        assert "RESUMEN DEL DÍA" in Notifier.format_daily_summary(summary)

        ts_now = pd.Timestamp.now(tz="UTC")
        rep = Notifier.format_24h_report([
            BacktestTrade("BNB/USDT", "momentum_breakout", "BUY", ts_now, ts_now, 600.0, 605.0, "TP", 0.77, 1.2, 10.0),
            BacktestTrade("ETH/USDT", "momentum_breakout", "SELL", ts_now, ts_now, 3000.0, 2995.0, "OPEN", 0.1, 0.2, 5.0),
        ])
        assert "ENTRADAS EN LAS ÚLTIMAS 24 HORAS (2)" in rep
        assert "Aún abierta" in rep
        await db.close()

    asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
