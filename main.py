"""
Orquestador principal del bot local de avisos de trading (100% modo alertas).
Integra: Motor causal (ADX/RVOL/MTF), MetaFilter (HMM+LightGBM), Paper Ledger,
Throttling de correlación y alertas por Telegram / ntfy.sh.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import signal
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from backtest import fetch_recent_24h_trades
from data_feed import BinanceDataFeed
from database import Database
from notifier import Notifier
from strategy import MetaFilter, SignalEngine, StrategyName, parse_timeframe_to_timedelta

logger = logging.getLogger("trading_bot")


def configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def run_bot() -> None:
    load_dotenv()

    configure_logging(os.getenv("LOG_LEVEL", "INFO"))

    symbols_raw = os.getenv("SYMBOLS", "BTC/USDT,ETH/USDT")
    symbols = [s.strip().upper() for s in symbols_raw.split(",") if s.strip()]
    timeframe = os.getenv("TIMEFRAME", "5m").strip()
    htf_timeframe = os.getenv("HTF_TIMEFRAME", "1h").strip()
    use_mtf_filter = os.getenv("USE_MTF_FILTER", "true").strip().lower() in ("1", "true", "yes")
    strict_mtf = os.getenv("STRICT_MTF", "true").strip().lower() in ("1", "true", "yes")
    use_vwap_filter = os.getenv("USE_VWAP_FILTER", "true").strip().lower() in ("1", "true", "yes")
    use_btc_filter = os.getenv("USE_BTC_FILTER", "true").strip().lower() in ("1", "true", "yes")
    sess_start = int(os.getenv("SESSION_START_UTC", "7"))
    sess_end = int(os.getenv("SESSION_END_UTC", "21"))
    strategy_name: StrategyName = os.getenv("STRATEGY", "momentum_breakout").strip()  # type: ignore[assignment]
    breakout_period = int(os.getenv("BREAKOUT_PERIOD", "20"))
    atr_sl_mult = float(os.getenv("ATR_SL_MULT", "1.5"))
    atr_tp_mult = float(os.getenv("ATR_TP_MULT", "1.2"))
    min_atr_pct = float(os.getenv("MIN_ATR_PCT", "0.0025"))
    max_hold_minutes = int(os.getenv("MAX_HOLD_MINUTES", "45"))
    cooldown_minutes = int(os.getenv("COOLDOWN_MINUTES", "30"))
    max_correlated_alerts = int(os.getenv("MAX_CORRELATED_ALERTS", "3"))
    notify_virtual_exits = os.getenv("NOTIFY_VIRTUAL_EXITS", "true").strip().lower() in ("1", "true", "yes")
    use_trailing_stop = os.getenv("USE_TRAILING_STOP", "true").strip().lower() in ("1", "true", "yes")
    be_trigger_atr = float(os.getenv("BE_TRIGGER_ATR", "1.2"))
    trail_atr_mult = float(os.getenv("TRAIL_ATR_MULT", "1.0"))
    max_spread_bps = float(os.getenv("MAX_SPREAD_BPS", "15.0"))
    daily_summary_utc = os.getenv("DAILY_SUMMARY_UTC", "21:05").strip()
    use_meta_filter = os.getenv("USE_META_FILTER", "false").strip().lower() in ("1", "true", "yes")
    meta_model_path = os.getenv("META_MODEL_PATH", "meta_filter.joblib").strip()

    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    ntfy_topic = os.getenv("NTFY_TOPIC", "")
    ntfy_server = os.getenv("NTFY_SERVER", "https://ntfy.sh")

    db_path = Path(__file__).parent / "alerts.db"
    db = Database(db_path=db_path)
    await db.init_db()

    resolved_model_path = (Path(__file__).parent / meta_model_path) if meta_model_path else None
    meta_filter = MetaFilter.load_or_fallback(resolved_model_path)

    engine = SignalEngine(
        strategy=strategy_name,
        breakout_period=breakout_period,
        atr_sl_mult=atr_sl_mult,
        atr_tp_mult=atr_tp_mult,
        max_hold_minutes=max_hold_minutes,
        min_atr_pct=min_atr_pct,
        use_mtf_filter=use_mtf_filter,
        strict_mtf=strict_mtf,
        use_vwap_filter=use_vwap_filter,
        use_btc_filter=use_btc_filter,
        session_utc_hours=(sess_start, sess_end),
        timeframe=timeframe,
        htf_timeframe=htf_timeframe,
        use_meta_filter=use_meta_filter,
        meta_filter=meta_filter,
    )

    tf_delta = parse_timeframe_to_timedelta(timeframe)
    feed_holder: dict[str, BinanceDataFeed] = {}

    def get_status() -> dict:
        feed = feed_holder.get("feed")
        return {
            "symbols": symbols,
            "timeframe": timeframe,
            "htf_timeframe": htf_timeframe if use_mtf_filter else "Off",
            "strategy": strategy_name,
            "heartbeat_age_sec": feed.last_heartbeat_age_sec if feed else 0.0,
        }

    async def fetch_24h_lookback():
        tf_min = tf_delta.total_seconds() / 60.0
        max_hold_bars = max(1, math.ceil(max_hold_minutes / tf_min))
        cooldown_bars = max(1, math.ceil(cooldown_minutes / tf_min))
        return await asyncio.to_thread(
            fetch_recent_24h_trades,
            symbols,
            engine,
            max_hold_bars,
            cooldown_bars,
            use_trailing_stop,
            trail_atr_mult,
        )

    notifier = Notifier(
        telegram_token=telegram_token,
        telegram_chat_id=telegram_chat_id,
        database=db,
        ntfy_topic=ntfy_topic,
        ntfy_server=ntfy_server,
        status_provider=get_status,
        lookback_24h_provider=fetch_24h_lookback,
    )

    async def handle_closed_candle(
        symbol: str,
        df: pd.DataFrame,
        htf_df: pd.DataFrame | None,
    ) -> None:
        feed_ref = feed_holder.get("feed")
        btc_df = feed_ref.buffers.get("BTC/USDT") if feed_ref else None
        btc_htf_df = feed_ref.htf_buffers.get("BTC/USDT") if feed_ref else None
        sig = engine.evaluate_latest(
            df,
            htf_df=htf_df,
            btc_df=btc_df,
            btc_htf_df=btc_htf_df,
            symbol=symbol,
        )

        # 1) Evaluar primero posiciones virtuales abiertas en el Paper Ledger
        last_bar = df.iloc[-1]
        candle_close_dt = (df.index[-1] + tf_delta).to_pydatetime()
        is_sma5_exit = sig is not None and sig.signal_type == "EXIT"
        closed_positions = await db.evaluate_open_positions(
            symbol=symbol,
            high=float(last_bar["high"]),
            low=float(last_bar["low"]),
            close=float(last_bar["close"]),
            candle_close_time=candle_close_dt,
            exit_signal=is_sma5_exit,
            be_trigger_atr=be_trigger_atr,
            use_trailing_stop=use_trailing_stop,
            trail_atr_mult=trail_atr_mult,
        )
        for closed in closed_positions:
            logger.info(
                "CIERRE PAPER %s | %s | PnL: %+.2f%% (%.2fR) | %.1f min",
                closed["symbol"],
                closed["status"],
                closed["pnl_pct"],
                closed["r_multiple"],
                closed["hold_minutes"],
            )
            if notify_virtual_exits and not notifier.paused:
                await notifier.notify_virtual_exit(closed)

        if sig is None:
            return

        if notifier.paused:
            logger.info("Bot pausado; señal %s %s (%s) omitida.", symbol, sig.signal_type, sig.strategy)
            return

        # Solo emitir EXIT si realmente había una posición abierta en ese símbolo
        if sig.signal_type == "EXIT" and not closed_positions and not await db.has_open_position(symbol):
            return

        candle_ts_iso = sig.timestamp.isoformat()
        if await db.was_candle_signaled(symbol, sig.strategy, candle_ts_iso):
            return

        check_cd = sig.signal_type in ("BUY", "SELL")
        if check_cd and await db.is_on_cooldown(symbol, sig.strategy, cooldown_minutes):
            logger.info("Señal en cooldown (%dm) para %s / %s.", cooldown_minutes, symbol, sig.strategy)
            return

        if check_cd and max_correlated_alerts > 0:
            recent_same_dir = await db.count_recent_correlated_signals(sig.signal_type, window_minutes=15)
            if recent_same_dir >= max_correlated_alerts:
                logger.info(
                    "Throttling de correlación: ya hay %d alertas %s en los últimos 15m. Omitiendo %s.",
                    recent_same_dir,
                    sig.signal_type,
                    symbol,
                )
                return

        obi_top5, spread_bps = feed_ref.get_microstructure(symbol) if feed_ref else (None, None)
        best_bid, best_ask = feed_ref.get_best_bid_ask(symbol) if feed_ref else (None, None)
        if check_cd and spread_bps is not None and spread_bps > max_spread_bps:
            logger.warning(
                "Alerta %s %s vetada por spread alto (%.2f bps > %.2f bps).",
                symbol,
                sig.signal_type,
                spread_bps,
                max_spread_bps,
            )
            return

        await db.record_signal(
            {
                "timestamp": candle_ts_iso,
                "symbol": symbol,
                "timeframe": timeframe,
                "strategy": sig.strategy,
                "signal_type": sig.signal_type,
                "close_price": sig.close_price,
                "stop_loss": sig.stop_loss,
                "take_profit": sig.take_profit,
                "atr_14": sig.atr_14,
                "volatility_regime": sig.volatility_regime,
                "meta_probability": sig.meta_probability,
                "obi_top5": obi_top5,
                "spread_bps": spread_bps,
                "notes": sig.notes,
            },
            update_cooldown=check_cd,
        )

        if check_cd and sig.stop_loss is not None and sig.take_profit is not None:
            await db.open_virtual_position(
                symbol=symbol,
                timeframe=timeframe,
                strategy=sig.strategy,
                side=sig.signal_type,
                entry_price=sig.close_price,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                atr_14=sig.atr_14,
                opened_at=candle_close_dt,
                max_hold_minutes=max_hold_minutes,
            )

        logger.info(
            "SEÑAL %s | %s %s | Estrategia: %s | Cierre: %.4f | HTF: %s | Régimen: %s",
            sig.signal_type,
            symbol,
            timeframe,
            sig.strategy,
            sig.close_price,
            sig.mtf_trend,
            sig.volatility_regime,
        )
        await notifier.notify_signal(
            symbol,
            timeframe,
            sig,
            obi_top5=obi_top5,
            spread_bps=spread_bps,
            best_bid=best_bid,
            best_ask=best_ask,
        )

    context_symbols = ["BTC/USDT"] if (use_btc_filter and "BTC/USDT" not in symbols) else []
    feed = BinanceDataFeed(
        symbols=symbols,
        context_symbols=context_symbols,
        timeframe=timeframe,
        htf_timeframe=htf_timeframe if use_mtf_filter else None,
        on_candle_closed=handle_closed_candle,
    )
    feed_holder["feed"] = feed

    stop_event = asyncio.Event()

    def request_shutdown() -> None:
        logger.info("Señal de apagado recibida. Deteniendo servicios de forma limpia...")
        feed.stop()
        notifier.stop()
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig_obj = getattr(signal, sig_name, None)
        if sig_obj is None:
            continue
        try:
            loop.add_signal_handler(sig_obj, request_shutdown)
        except NotImplementedError:
            signal.signal(sig_obj, lambda *_: request_shutdown())

    logger.info(
        "Iniciando bot de alertas (100%% modo avisos) | %d pares | TF: %s (MTF: %s) | Estrategia: %s | Time-Stop: %dm",
        len(symbols),
        timeframe,
        htf_timeframe if use_mtf_filter else "Off",
        strategy_name,
        max_hold_minutes,
    )

    async def daily_summary_loop() -> None:
        """Envía el resumen diario automático a la hora UTC configurada (ej. 21:05)."""
        try:
            hh_str, mm_str = daily_summary_utc.split(":")
            target_h, target_m = int(hh_str), int(mm_str)
        except Exception:
            target_h, target_m = 21, 5

        while not stop_event.is_set():
            now_utc = datetime.now(timezone.utc)
            next_run = now_utc.replace(hour=target_h, minute=target_m, second=0, microsecond=0)
            if next_run <= now_utc:
                next_run += timedelta(days=1)
            wait_sec = (next_run - now_utc).total_seconds()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=wait_sec)
                break
            except asyncio.TimeoutError:
                summary = await db.get_daily_summary(datetime.now(timezone.utc))
                await notifier.send_daily_summary(summary)

    feed_task = asyncio.create_task(feed.run(), name="data_feed")
    commands_task = asyncio.create_task(notifier.poll_commands(), name="telegram_commands")
    summary_task = asyncio.create_task(daily_summary_loop(), name="daily_summary")

    try:
        await stop_event.wait()
    finally:
        feed.stop()
        notifier.stop()
        for task in (feed_task, commands_task, summary_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(feed_task, commands_task, summary_task, return_exceptions=True)
        await notifier.close()
        await db.close()
        logger.info("Bot detenido limpiamente.")


if __name__ == "__main__":
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        sys.exit(0)
