"""
Cliente de datos de mercado asíncrono (Binance Spot por defecto, adaptable a CCXT/Alpaca).

Características:
- Precarga concurrente (semáforo controlado) vía REST para múltiples pares y MTF.
- Suscripción WebSocket combinada al timeframe operativo y al timeframe superior (HTF).
- Dispara el callback ÚNICAMENTE al cierre confirmado de cada vela (`is_closed == True`).
- Backfill automático vía REST tras reconexión, backoff exponencial + jitter (1s-30s) y watchdog.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import ccxt
import pandas as pd
import websockets

logger = logging.getLogger(__name__)

CandleClosedCallback = Callable[[str, pd.DataFrame, pd.DataFrame | None], Awaitable[None]]


class BinanceDataFeed:
    """Feed de velas OHLCV en tiempo real (operativo + HTF opcional) usando Binance Spot."""

    BINANCE_WS_BASE = "wss://stream.binance.com:9443/stream"

    def __init__(
        self,
        symbols: list[str],
        timeframe: str,
        on_candle_closed: CandleClosedCallback,
        context_symbols: list[str] | None = None,
        htf_timeframe: str | None = "1h",
        warmup_candles: int = 350,
        htf_warmup_candles: int = 120,
        max_buffer_candles: int = 600,
        watchdog_timeout_sec: float = 90.0,
        base_backoff_sec: float = 1.0,
        max_backoff_sec: float = 30.0,
    ) -> None:
        self.symbols = [s.strip().upper() for s in symbols if s.strip()]
        self._alert_symbols: set[str] = set(self.symbols)
        ctx = [s.strip().upper() for s in (context_symbols or []) if s.strip()]
        self._all_symbols: list[str] = list(dict.fromkeys(self.symbols + ctx))
        self.timeframe = timeframe.strip()
        self.htf_timeframe = htf_timeframe.strip() if htf_timeframe and htf_timeframe.strip() else None
        if self.htf_timeframe == self.timeframe:
            self.htf_timeframe = None

        self.on_candle_closed = on_candle_closed
        self.warmup_candles = warmup_candles
        self.htf_warmup_candles = htf_warmup_candles
        self.max_buffer_candles = max_buffer_candles
        self.watchdog_timeout_sec = watchdog_timeout_sec
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec

        self.buffers: dict[str, pd.DataFrame] = {}
        self.htf_buffers: dict[str, pd.DataFrame] = {}
        self.microstructure: dict[str, dict[str, float]] = {}
        self._stop_event = asyncio.Event()
        self._last_message_ts: float = time.monotonic()
        self._last_closed_candle_ts: dict[str, pd.Timestamp] = {}

        self._stream_to_symbol: dict[str, str] = {
            s.replace("/", "").lower(): s for s in self._all_symbols
        }
        self._exchange = ccxt.binance({"enableRateLimit": True})

    @property
    def last_heartbeat_age_sec(self) -> float:
        return max(0.0, time.monotonic() - self._last_message_ts)

    def get_last_closed_timestamps(self) -> dict[str, str]:
        return {sym: ts.isoformat() for sym, ts in self._last_closed_candle_ts.items()}

    def get_microstructure(self, symbol: str, max_age_sec: float = 30.0) -> tuple[float | None, float | None]:
        """Devuelve (obi_top5, spread_bps) recientes para `symbol`, o (None, None) si no hay dato fresco."""
        snap = self.microstructure.get(symbol)
        if not snap or (time.monotonic() - snap["updated_ts"]) > max_age_sec:
            return None, None
        return snap["obi_top5"], snap["spread_bps"]

    def get_best_bid_ask(self, symbol: str, max_age_sec: float = 30.0) -> tuple[float | None, float | None]:
        """Devuelve (best_bid, best_ask) recientes para entrada Limit Post-Only inmediata."""
        snap = self.microstructure.get(symbol)
        if not snap or (time.monotonic() - snap["updated_ts"]) > max_age_sec:
            return None, None
        return snap.get("best_bid"), snap.get("best_ask")

    @staticmethod
    def _ohlcv_to_df(ohlcv: list[list[Any]], drop_last_open: bool = True) -> pd.DataFrame:
        df = pd.DataFrame(
            ohlcv,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp").sort_index()
        df = df.astype({"open": float, "high": float, "low": float, "close": float, "volume": float})
        if drop_last_open and len(df) > 1:
            df = df.iloc[:-1]
        return df

    async def _preload_symbol(self, symbol: str, sem: asyncio.Semaphore) -> None:
        async with sem:
            ohlcv = await asyncio.to_thread(
                self._exchange.fetch_ohlcv,
                symbol,
                self.timeframe,
                None,
                self.warmup_candles,
            )
            if not ohlcv:
                raise RuntimeError(f"No se recibieron velas históricas para {symbol}")
            df = self._ohlcv_to_df(ohlcv, drop_last_open=True).tail(self.max_buffer_candles)
            self.buffers[symbol] = df
            self._last_closed_candle_ts[symbol] = df.index[-1]

            if self.htf_timeframe:
                htf_ohlcv = await asyncio.to_thread(
                    self._exchange.fetch_ohlcv,
                    symbol,
                    self.htf_timeframe,
                    None,
                    self.htf_warmup_candles,
                )
                if htf_ohlcv:
                    self.htf_buffers[symbol] = self._ohlcv_to_df(htf_ohlcv, drop_last_open=True).tail(300)

            logger.info(
                "Precarga lista para %s (%s: %d velas%s)",
                symbol,
                self.timeframe,
                len(df),
                f", {self.htf_timeframe}: {len(self.htf_buffers.get(symbol, []))}" if self.htf_timeframe else "",
            )

    async def preload_history(self) -> None:
        """Precarga velas históricas en paralelo controlado para todos los símbolos y contexto."""
        logger.info("Precargando historial para %d símbolos (%s)...", len(self._all_symbols), self.timeframe)
        sem = asyncio.Semaphore(4)
        await asyncio.gather(*(self._preload_symbol(sym, sem) for sym in self._all_symbols))

    async def _backfill_after_reconnect(self) -> None:
        """Sincroniza vía REST las velas cerradas perdidas tras una desconexión del WS."""
        sem = asyncio.Semaphore(4)

        async def _sync_one(symbol: str) -> None:
            async with sem:
                for tf, store in (
                    (self.timeframe, self.buffers),
                    *(([(self.htf_timeframe, self.htf_buffers)] if self.htf_timeframe else [])),
                ):
                    existing = store.get(symbol)
                    if existing is None or existing.empty:
                        continue
                    since_ms = int(existing.index[-1].timestamp() * 1000)
                    try:
                        ohlcv = await asyncio.to_thread(self._exchange.fetch_ohlcv, symbol, tf, since_ms, 100)
                    except Exception as exc:
                        logger.warning("Error backfill %s (%s): %s", symbol, tf, exc)
                        continue
                    if not ohlcv or len(ohlcv) <= 1:
                        continue
                    df_new = self._ohlcv_to_df(ohlcv, drop_last_open=True)
                    merged = pd.concat([existing, df_new])
                    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                    store[symbol] = merged.tail(self.max_buffer_candles)
                    if tf == self.timeframe:
                        self._last_closed_candle_ts[symbol] = store[symbol].index[-1]

        await asyncio.gather(*(_sync_one(sym) for sym in self._all_symbols))
        logger.info("Backfill REST completado tras reconexión.")

    def _build_ws_url(self) -> str:
        streams = [f"{stream_sym}@kline_{self.timeframe}" for stream_sym in self._stream_to_symbol]
        if self.htf_timeframe:
            streams.extend(f"{stream_sym}@kline_{self.htf_timeframe}" for stream_sym in self._stream_to_symbol)
        for sym in self._alert_symbols:
            stream_sym = sym.replace("/", "").lower()
            streams.append(f"{stream_sym}@depth5@100ms")
        return f"{self.BINANCE_WS_BASE}?streams={'/'.join(streams)}"

    async def run(self) -> None:
        """Bucle principal del WebSocket con exponential backoff + jitter (1s-30s) y watchdog."""
        if not self.buffers:
            await self.preload_history()

        attempt = 0
        was_disconnected = False
        url = self._build_ws_url()

        while not self._stop_event.is_set():
            try:
                if was_disconnected:
                    await self._backfill_after_reconnect()
                    was_disconnected = False

                logger.info("Conectando al WebSocket de Binance (%d símbolos)...", len(self.symbols))
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                ) as ws:
                    attempt = 0
                    self._last_message_ts = time.monotonic()
                    logger.info("WebSocket conectado correctamente.")

                    watchdog_task = asyncio.create_task(self._watchdog(ws))
                    try:
                        await self._consume_messages(ws)
                    finally:
                        watchdog_task.cancel()
                        try:
                            await watchdog_task
                        except asyncio.CancelledError:
                            pass

            except asyncio.CancelledError:
                logger.info("DataFeed cancelado.")
                break
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                was_disconnected = True
                attempt += 1
                delay = min(self.base_backoff_sec * (2 ** (attempt - 1)), self.max_backoff_sec)
                jitter = random.uniform(0.0, delay * 0.3)
                total_wait = min(self.max_backoff_sec, delay + jitter)
                logger.warning(
                    "Desconexión en WebSocket (%s). Reintento #%d en %.2fs...",
                    exc,
                    attempt,
                    total_wait,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=total_wait)
                except asyncio.TimeoutError:
                    continue

    async def _watchdog(self, ws: Any) -> None:
        """Vigila la recepción de mensajes; si supera watchdog_timeout_sec, cierra el WS."""
        while not self._stop_event.is_set():
            await asyncio.sleep(min(15.0, self.watchdog_timeout_sec / 3.0))
            age = time.monotonic() - self._last_message_ts
            if age > self.watchdog_timeout_sec:
                logger.error(
                    "Heartbeat watchdog expirado (%.1fs sin mensajes). Forzando reconexión...",
                    age,
                )
                await ws.close()
                break

    async def _consume_messages(self, ws: Any) -> None:
        """Lee mensajes del stream combinado y procesa únicamente velas cerradas."""
        async for raw_msg in ws:
            if self._stop_event.is_set():
                break

            self._last_message_ts = time.monotonic()
            payload = json.loads(raw_msg)
            stream_name = str(payload.get("stream", ""))
            data = payload.get("data", payload)

            # Actualización liviana de Order Book Top-5 (@depth5@100ms)
            if "@depth5" in stream_name and "bids" in data and "asks" in data:
                stream_sym = stream_name.split("@", 1)[0].lower()
                symbol = self._stream_to_symbol.get(stream_sym)
                bids = data.get("bids", [])
                asks = data.get("asks", [])
                if symbol and bids and asks:
                    best_bid = float(bids[0][0])
                    best_ask = float(asks[0][0])
                    mid = (best_bid + best_ask) / 2.0
                    if mid > 0.0:
                        spread_bps = ((best_ask - best_bid) / mid) * 10000.0
                        bid_vol = sum(float(b[1]) for b in bids[:5])
                        ask_vol = sum(float(a[1]) for a in asks[:5])
                        tot_vol = bid_vol + ask_vol
                        obi = ((bid_vol - ask_vol) / tot_vol) if tot_vol > 0.0 else 0.0
                        self.microstructure[symbol] = {
                            "best_bid": best_bid,
                            "best_ask": best_ask,
                            "obi_top5": obi,
                            "spread_bps": spread_bps,
                            "updated_ts": self._last_message_ts,
                        }
                continue

            if data.get("e") != "kline":
                continue

            kline = data.get("k", {})
            is_closed = bool(kline.get("x", False))
            if not is_closed:
                continue

            stream_sym = str(kline.get("s", "")).lower()
            symbol = self._stream_to_symbol.get(stream_sym)
            kline_tf = str(kline.get("i", ""))
            if symbol is None:
                continue

            candle_ts = pd.to_datetime(int(kline["t"]), unit="ms", utc=True)
            row = pd.DataFrame(
                [
                    {
                        "open": float(kline["o"]),
                        "high": float(kline["h"]),
                        "low": float(kline["l"]),
                        "close": float(kline["c"]),
                        "volume": float(kline["v"]),
                    }
                ],
                index=pd.DatetimeIndex([candle_ts], name="timestamp"),
            )

            # Si es vela HTF cerrada, actualizar buffer HTF y continuar
            if self.htf_timeframe and kline_tf == self.htf_timeframe:
                htf_df = self.htf_buffers.get(symbol)
                if htf_df is None:
                    self.htf_buffers[symbol] = row
                else:
                    if candle_ts in htf_df.index:
                        htf_df.loc[candle_ts] = row.iloc[0]
                    else:
                        htf_df = pd.concat([htf_df, row]).sort_index()
                    self.htf_buffers[symbol] = htf_df.tail(300)
                continue

            if kline_tf != self.timeframe:
                continue

            df = self.buffers.get(symbol)
            if df is None:
                self.buffers[symbol] = row
            else:
                if candle_ts in df.index:
                    df.loc[candle_ts] = row.iloc[0]
                else:
                    df = pd.concat([df, row]).sort_index()
                self.buffers[symbol] = df.tail(self.max_buffer_candles)

            self._last_closed_candle_ts[symbol] = candle_ts
            if symbol not in self._alert_symbols:
                # Símbolo solo de contexto (ej. BTC/USDT): actualiza buffer pero no dispara alertas
                continue

            htf_copy = self.htf_buffers[symbol].copy() if symbol in self.htf_buffers else None

            try:
                await self.on_candle_closed(symbol, self.buffers[symbol].copy(), htf_copy)
            except Exception as exc:
                logger.exception("Error procesando vela cerrada para %s: %s", symbol, exc)

    def stop(self) -> None:
        """Señaliza la detención limpia del feed."""
        self._stop_event.set()
