"""
Módulo de notificaciones asíncronas para Telegram (con botones interactivos y resumen diario)
y ntfy.sh. Usa aiohttp.ClientSession para permitir cancelación instantánea al apagar el bot.
"""

from __future__ import annotations

import asyncio
import html
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp

from database import Database
from strategy import TradingSignal

logger = logging.getLogger(__name__)


class Notifier:
    """
    Gestiona el envío de alertas a Telegram y ntfy.sh, botones interactivos inline,
    resumen diario automático y comandos: /start, /status, /pause, /resume, /history, /metrics, /positions, /summary.
    """

    def __init__(
        self,
        telegram_token: str,
        telegram_chat_id: str,
        database: Database,
        ntfy_topic: str = "",
        ntfy_server: str = "https://ntfy.sh",
        status_provider: Callable[[], dict[str, Any]] | None = None,
        lookback_24h_provider: Callable[[], Awaitable[list[Any]]] | None = None,
    ) -> None:
        self.telegram_token = telegram_token.strip()
        self.telegram_chat_id = str(telegram_chat_id).strip()
        self.database = database
        self.ntfy_topic = ntfy_topic.strip()
        self.ntfy_server = ntfy_server.rstrip("/")
        self.status_provider = status_provider
        self.lookback_24h_provider = lookback_24h_provider

        self.paused: bool = False
        self._stop_event = asyncio.Event()
        self._update_offset: int = 0
        self._session: aiohttp.ClientSession | None = None

    @property
    def telegram_enabled(self) -> bool:
        return (
            bool(self.telegram_token)
            and bool(self.telegram_chat_id)
            and "your_telegram" not in self.telegram_token
            and "your_telegram" not in self.telegram_chat_id
        )

    @property
    def ntfy_enabled(self) -> bool:
        return bool(self.ntfy_topic)

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        """Cierra la sesión HTTP asíncrona."""
        self._stop_event.set()
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    def _main_keyboard(self) -> dict[str, Any]:
        """Teclado inline interactivo para operar el bot sin escribir comandos."""
        toggle_btn = (
            {"text": "▶️ Reanudar", "callback_data": "/resume"}
            if self.paused
            else {"text": "⏸️ Pausar", "callback_data": "/pause"}
        )
        return {
            "inline_keyboard": [
                [toggle_btn, {"text": "📊 Estado", "callback_data": "/status"}],
                [
                    {"text": "📈 Métricas", "callback_data": "/metrics"},
                    {"text": "📌 Abiertas", "callback_data": "/positions"},
                ],
                [
                    {"text": "📅 Resumen Hoy", "callback_data": "/summary"},
                    {"text": "🔍 Últimas 24h", "callback_data": "/24h"},
                    {"text": "📜 Historial", "callback_data": "/history"},
                ],
            ]
        }

    @staticmethod
    def format_telegram_alert(
        symbol: str,
        timeframe: str,
        signal: TradingSignal,
        obi_top5: float | None = None,
        spread_bps: float | None = None,
        best_bid: float | None = None,
        best_ask: float | None = None,
    ) -> str:
        """Formatea la alerta de Telegram con precio Limit Post-Only inmediato (Best Bid/Ask) y microestructura."""
        emoji = {"BUY": "🟢", "SELL": "🔴", "EXIT": "🟡"}.get(signal.signal_type, "⚪")
        sl_text = f"{signal.stop_loss:,.4f}" if signal.stop_loss is not None else "N/A (Salida)"
        tp_text = f"{signal.take_profit:,.4f}" if signal.take_profit is not None else "N/A (Salida)"

        limit_line = ""
        if signal.signal_type == "BUY":
            px = best_bid if best_bid is not None else signal.close_price
            lbl = "Best Bid" if best_bid is not None else "Cierre"
            limit_line = f"• <b>Entrada Limit Post-Only ({lbl}):</b> <code>{px:,.4f}</code>\n"
        elif signal.signal_type == "SELL":
            px = best_ask if best_ask is not None else signal.close_price
            lbl = "Best Ask" if best_ask is not None else "Cierre"
            limit_line = f"• <b>Entrada Limit Post-Only ({lbl}):</b> <code>{px:,.4f}</code>\n"

        micro_line = ""
        if obi_top5 is not None and spread_bps is not None:
            micro_line = f"• <b>Libro (OBI Top-5 / Spread):</b> <code>{obi_top5:+.2f}</code> / <code>{spread_bps:.1f} bps</code>\n"

        return (
            f"{emoji} <b>ALERTA DE TRADING ({html.escape(signal.signal_type)})</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"• <b>Símbolo:</b> <code>{html.escape(symbol)}</code>\n"
            f"• <b>Temporalidad:</b> <code>{html.escape(timeframe)}</code> (HTF: {html.escape(signal.mtf_trend)})\n"
            f"• <b>Estrategia activada:</b> {html.escape(signal.strategy)}\n"
            f"• <b>Precio de cierre:</b> <code>{signal.close_price:,.4f}</code>\n"
            f"{limit_line}"
            f"• <b>Stop-Loss sugerido (1.5x ATR-14):</b> <code>{sl_text}</code>\n"
            f"• <b>Take-Profit sugerido:</b> <code>{tp_text}</code>\n"
            f"• <b>Time-Stop máximo:</b> {signal.max_hold_minutes} min\n"
            f"• <b>Régimen de volatilidad:</b> {html.escape(signal.volatility_regime)}\n"
            f"{micro_line}"
            f"• <b>Detalle:</b> {html.escape(signal.notes)}\n"
            f"• <b>Vela UTC:</b> <code>{signal.timestamp.isoformat()}</code>"
        )

    @staticmethod
    def format_virtual_exit_alert(closed_pos: dict[str, Any]) -> str:
        """Formatea el aviso de cierre de una posición virtual (Paper Ledger)."""
        pnl = float(closed_pos["pnl_pct"])
        r_mult = float(closed_pos["r_multiple"])
        icon = "✅" if pnl > 0 else ("🛡️" if closed_pos["status"] in ("CLOSED_BE", "CLOSED_TRAIL") else "❌")
        status_label = {
            "CLOSED_TP": "Take-Profit alcanzado",
            "CLOSED_SL": "Stop-Loss alcanzado",
            "CLOSED_BE": "Break-Even protegido (+1.0 ATR)",
            "CLOSED_TRAIL": "Trailing Stop ejecutado",
            "CLOSED_EXIT": "Salida técnica (SMA-5)",
            "CLOSED_TIMEOUT": "Time-Stop expirado",
        }.get(closed_pos["status"], closed_pos["status"])

        return (
            f"{icon} <b>CIERRE PAPER ({html.escape(closed_pos['symbol'])})</b>\n"
            f"• <b>Motivo:</b> {html.escape(status_label)}\n"
            f"• <b>Lado / Estrategia:</b> {html.escape(closed_pos['side'])} / {html.escape(closed_pos['strategy'])}\n"
            f"• <b>Entrada → Salida:</b> <code>{closed_pos['entry_price']:,.4f}</code> → <code>{closed_pos['exit_price']:,.4f}</code>\n"
            f"• <b>PnL neto (con fees):</b> <code>{pnl:+.2f}%</code> ({r_mult:+.2f}R)\n"
            f"• <b>Duración:</b> {closed_pos.get('hold_minutes', 0.0):.1f} min"
        )

    @staticmethod
    def format_daily_summary(summary: dict[str, Any]) -> str:
        """Formatea el resumen diario automático de cómo terminaron los trades."""
        return (
            f"📅 <b>RESUMEN DEL DÍA ({html.escape(summary['date'])} UTC)</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"• <b>Alertas emitidas hoy:</b> {summary['signals_count']}\n"
            f"• <b>Trades cerrados hoy:</b> {summary['closed_count']}\n"
            f"  ✅ Ganados: {summary['wins']} | 🛡️ Break-Even: {summary['breakevens']} | ❌ Perdidos: {summary['losses']}\n"
            f"• <b>Aún abiertos:</b> {summary['open_count']}\n"
            f"• <b>Win Rate del día:</b> {summary['win_rate']:.1f}%\n"
            f"• <b>Balance simulado hoy (neto):</b> <code>{summary['total_pnl_pct']:+.2f}%</code> ({summary['avg_r']:+.2f}R prom.)"
        )

    @staticmethod
    def format_24h_report(trades: list[Any]) -> str:
        """Formatea las entradas detectadas en las últimas 24h (útil tras tener el bot apagado)."""
        if not trades:
            return "📭 <b>Últimas 24h:</b> No se cumplió ninguna entrada con los filtros actuales."

        reason_map = {
            "TP": ("✅", "Ganó (TP)"),
            "TRAIL": ("✅", "Ganó (Trailing)"),
            "BE": ("🛡️", "Empate (Break-Even)"),
            "SL": ("❌", "Perdió (SL)"),
            "TIMEOUT": ("⏱️", "Expiró (45m)"),
            "EXIT_SMA5": ("🟡", "Salida SMA-5"),
            "OPEN": ("⏳", "Aún abierta / En curso"),
        }

        lines = [f"🔍 <b>ENTRADAS EN LAS ÚLTIMAS 24 HORAS ({len(trades)})</b>"]
        wins = 0
        closed_cnt = 0
        total_pnl = 0.0

        for t in trades[-12:]:  # Limitar a últimas 12 para no exceder largo de Telegram
            icon, label = reason_map.get(t.reason, ("⚪", t.reason))
            dt_obj = t.entry_time.to_pydatetime() if hasattr(t.entry_time, "to_pydatetime") else t.entry_time
            local_time = dt_obj.astimezone().strftime("%d/%m %H:%M")
            if t.reason != "OPEN":
                closed_cnt += 1
                total_pnl += float(t.net_pnl_pct)
                if t.net_pnl_pct > 0:
                    wins += 1
            pnl_txt = f"{t.net_pnl_pct:+.2f}%" if t.reason != "OPEN" else "en curso"
            lines.append(
                f"{icon} <code>{local_time}</code> | <b>{html.escape(t.symbol)}</b> [{html.escape(t.side)}] "
                f"@ <code>{t.entry_price:,.4f}</code> → {html.escape(label)} (<code>{pnl_txt}</code>)"
            )

        if closed_cnt > 0:
            wr = (wins / closed_cnt) * 100.0
            lines.append(f"\n📊 <b>Cerradas:</b> {closed_cnt} | <b>Win Rate:</b> {wr:.1f}% | <b>PnL (Maker):</b> <code>{total_pnl:+.2f}%</code>")
        return "\n".join(lines)

    async def send_telegram_message(
        self,
        text: str,
        chat_id: str | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> bool:
        """Envía un mensaje HTML a Telegram de forma asíncrona."""
        if not self.telegram_enabled:
            logger.info("Telegram no configurado (placeholders). Mensaje omitido:\n%s", text)
            return False

        target_chat = chat_id or self.telegram_chat_id
        url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
        payload: dict[str, Any] = {
            "chat_id": target_chat,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        try:
            session = await self._get_session()
            timeout = aiohttp.ClientTimeout(total=15)
            async with session.post(url, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.error("Error enviando a Telegram (%s): %s", resp.status, body)
                    return False
                return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Excepción enviando mensaje a Telegram: %s", exc)
            return False

    async def _answer_callback_query(self, callback_id: str) -> None:
        if not self.telegram_enabled or not callback_id:
            return
        url = f"https://api.telegram.org/bot{self.telegram_token}/answerCallbackQuery"
        try:
            session = await self._get_session()
            async with session.post(url, json={"callback_query_id": callback_id}, timeout=aiohttp.ClientTimeout(total=10)):
                pass
        except Exception:
            pass

    async def send_ntfy_alert(
        self,
        symbol: str,
        timeframe: str,
        signal: TradingSignal,
        priority: str = "high",
    ) -> bool:
        """Envía una alerta de prioridad alta a ntfy.sh si está configurado."""
        if not self.ntfy_enabled:
            return False

        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        sl_text = f"{signal.stop_loss:.4f}" if signal.stop_loss is not None else "N/A"
        tp_text = f"{signal.take_profit:.4f}" if signal.take_profit is not None else "N/A"
        lim_text = f"{signal.limit_entry_price:.4f}" if signal.limit_entry_price is not None else "N/A"

        body = (
            f"Símbolo: {symbol} | {timeframe} (HTF: {signal.mtf_trend})\n"
            f"Estrategia: {signal.strategy} ({signal.signal_type})\n"
            f"Cierre: {signal.close_price:.4f} | Limit (-0.2 ATR): {lim_text}\n"
            f"SL (1.5x ATR-14): {sl_text} | TP: {tp_text} | Time-Stop: {signal.max_hold_minutes}m\n"
            f"Régimen: {signal.volatility_regime}\n"
            f"{signal.notes}"
        )
        headers = {
            "Title": f"[{signal.signal_type}] {symbol} ({timeframe}) - {signal.strategy}",
            "Priority": priority,
            "Tags": "chart_with_upwards_trend" if signal.signal_type == "BUY" else "warning",
        }

        try:
            session = await self._get_session()
            timeout = aiohttp.ClientTimeout(total=15)
            async with session.post(url, data=body.encode("utf-8"), headers=headers, timeout=timeout) as resp:
                if resp.status not in (200, 201):
                    resp_text = await resp.text()
                    logger.error("Error enviando a ntfy.sh (%s): %s", resp.status, resp_text)
                    return False
                return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Excepción enviando alerta a ntfy.sh: %s", exc)
            return False

    async def notify_signal(
        self,
        symbol: str,
        timeframe: str,
        signal: TradingSignal,
        high_priority_ntfy: bool = True,
        obi_top5: float | None = None,
        spread_bps: float | None = None,
        best_bid: float | None = None,
        best_ask: float | None = None,
    ) -> None:
        msg = self.format_telegram_alert(
            symbol,
            timeframe,
            signal,
            obi_top5=obi_top5,
            spread_bps=spread_bps,
            best_bid=best_bid,
            best_ask=best_ask,
        )
        await self.send_telegram_message(msg)
        if high_priority_ntfy and signal.signal_type in ("BUY", "SELL"):
            await self.send_ntfy_alert(symbol, timeframe, signal, priority="high")

    async def notify_virtual_exit(self, closed_pos: dict[str, Any]) -> None:
        msg = self.format_virtual_exit_alert(closed_pos)
        await self.send_telegram_message(msg)

    async def send_daily_summary(self, summary: dict[str, Any]) -> None:
        msg = self.format_daily_summary(summary)
        await self.send_telegram_message(msg, reply_markup=self._main_keyboard())

    async def poll_commands(self) -> None:
        """Bucle de long-polling para atender comandos y botones inline de Telegram."""
        if not self.telegram_enabled:
            logger.info("Polling de comandos Telegram deshabilitado (sin token válido).")
            return

        logger.info("Iniciando escucha de comandos y botones Telegram...")
        url = f"https://api.telegram.org/bot{self.telegram_token}/getUpdates"

        while not self._stop_event.is_set():
            try:
                session = await self._get_session()
                params = {"offset": self._update_offset, "timeout": 25}
                timeout = aiohttp.ClientTimeout(total=30)
                async with session.get(url, params=params, timeout=timeout) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        logger.warning("Error en getUpdates (%s): %s", resp.status, body)
                        await asyncio.sleep(5)
                        continue
                    data = await resp.json()

                for update in data.get("result", []):
                    self._update_offset = max(self._update_offset, int(update["update_id"]) + 1)
                    await self._handle_update(update)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning("Error en polling de Telegram: %s", exc)
                await asyncio.sleep(5)

    async def _handle_update(self, update: dict[str, Any]) -> None:
        cb = update.get("callback_query")
        if cb:
            chat_id = str(cb.get("message", {}).get("chat", {}).get("id", ""))
            text = str(cb.get("data", "")).strip()
            await self._answer_callback_query(str(cb.get("id", "")))
        else:
            message = update.get("message") or {}
            text = str(message.get("text", "")).strip()
            chat_id = str(message.get("chat", {}).get("id", ""))

        if not text.startswith("/") or not chat_id:
            return
        if chat_id != self.telegram_chat_id:
            logger.warning("Comando ignorado de chat no autorizado: %s", chat_id)
            return

        cmd = text.split()[0].lower().split("@")[0]
        if cmd == "/start":
            await self.send_telegram_message(
                "🤖 <b>Bot de Avisos de Trading activo (100% modo alertas)</b>\n"
                "Usa los botones de abajo para consultar estado, métricas o pausar avisos:",
                chat_id,
                reply_markup=self._main_keyboard(),
            )
        elif cmd == "/status":
            await self._cmd_status(chat_id)
        elif cmd == "/pause":
            self.paused = True
            await self.send_telegram_message(
                "⏸️ <b>Alertas pausadas.</b> El feed sigue actualizando velas.",
                chat_id,
                reply_markup=self._main_keyboard(),
            )
        elif cmd == "/resume":
            self.paused = False
            await self.send_telegram_message(
                "▶️ <b>Alertas reanudadas.</b>",
                chat_id,
                reply_markup=self._main_keyboard(),
            )
        elif cmd == "/history":
            await self._cmd_history(chat_id)
        elif cmd == "/metrics":
            await self._cmd_metrics(chat_id)
        elif cmd == "/positions":
            await self._cmd_positions(chat_id)
        elif cmd == "/summary":
            summary = await self.database.get_daily_summary()
            await self.send_telegram_message(
                self.format_daily_summary(summary),
                chat_id,
                reply_markup=self._main_keyboard(),
            )
        elif cmd == "/24h":
            await self._cmd_24h(chat_id)

    async def _cmd_24h(self, chat_id: str) -> None:
        if self.lookback_24h_provider is None:
            await self.send_telegram_message(
                "⚠️ Consulta de 24h no disponible.",
                chat_id,
                reply_markup=self._main_keyboard(),
            )
            return
        await self.send_telegram_message("⏳ Analizando velas de las últimas 24 horas en Binance...", chat_id)
        try:
            trades = await self.lookback_24h_provider()
            msg = self.format_24h_report(trades)
        except Exception as exc:
            logger.exception("Error calculando reporte de 24h: %s", exc)
            msg = f"❌ Error consultando las últimas 24h: {html.escape(str(exc))}"
        await self.send_telegram_message(msg, chat_id, reply_markup=self._main_keyboard())

    async def _cmd_status(self, chat_id: str) -> None:
        status = self.status_provider() if self.status_provider else {}
        total = await self.database.get_total_signals_count()
        estado = "⏸️ Pausado" if self.paused else "🟢 Activo"
        symbols = ", ".join(status.get("symbols", [])) or "N/A"
        tf = status.get("timeframe", "N/A")
        htf = status.get("htf_timeframe", "N/A")
        strat = status.get("strategy", "N/A")
        hb_age = status.get("heartbeat_age_sec", 0.0)

        msg = (
            f"📊 <b>ESTADO DEL BOT</b>\n"
            f"• <b>Estado:</b> {estado}\n"
            f"• <b>Pares ({len(status.get('symbols', []))}):</b> <code>{html.escape(symbols)}</code>\n"
            f"• <b>Timeframe:</b> <code>{html.escape(str(tf))}</code> (MTF: <code>{html.escape(str(htf))}</code>)\n"
            f"• <b>Estrategia:</b> {html.escape(str(strat))}\n"
            f"• <b>Último heartbeat WS:</b> hace {hb_age:.1f}s\n"
            f"• <b>Señales registradas:</b> {total}"
        )
        await self.send_telegram_message(msg, chat_id, reply_markup=self._main_keyboard())

    async def _cmd_history(self, chat_id: str) -> None:
        rows = await self.database.get_recent_history(limit=8)
        if not rows:
            await self.send_telegram_message(
                "📭 No hay señales registradas todavía.",
                chat_id,
                reply_markup=self._main_keyboard(),
            )
            return

        lines = ["📜 <b>ÚLTIMAS SEÑALES</b>"]
        for r in rows:
            lines.append(
                f"• <code>{html.escape(r['symbol'])}</code> [{html.escape(r['signal_type'])}] "
                f"{html.escape(r['strategy'])} @ <code>{r['close_price']:,.4f}</code> "
                f"({html.escape(r['volatility_regime'] or '-')})"
            )
        await self.send_telegram_message("\n".join(lines), chat_id, reply_markup=self._main_keyboard())

    async def _cmd_metrics(self, chat_id: str) -> None:
        m = await self.database.get_performance_metrics()
        msg = (
            f"📈 <b>MÉTRICAS PAPER TRADING (con fees 0.20%)</b>\n"
            f"• <b>Trades cerrados:</b> {m['closed_count']} (G: {m['wins']} / P: {m['losses']})\n"
            f"• <b>Abiertos ahora:</b> {m['open_count']}\n"
            f"• <b>Win Rate:</b> {m['win_rate']:.1f}%\n"
            f"• <b>Profit Factor:</b> {m['profit_factor']:.2f}\n"
            f"• <b>Expectancy:</b> {m['expectancy_r']:+.2f}R\n"
            f"• <b>PnL neto acumulado:</b> {m['total_pnl_pct']:+.2f}%\n"
            f"• <b>Duración promedio:</b> {m['avg_hold_minutes']:.1f} min"
        )
        await self.send_telegram_message(msg, chat_id, reply_markup=self._main_keyboard())

    async def _cmd_positions(self, chat_id: str) -> None:
        rows = await self.database.get_open_positions()
        if not rows:
            await self.send_telegram_message(
                "📭 No hay posiciones virtuales abiertas en este momento.",
                chat_id,
                reply_markup=self._main_keyboard(),
            )
            return
        lines = ["📌 <b>POSICIONES VIRTUALES ABIERTAS</b>"]
        for p in rows:
            lines.append(
                f"• <code>{html.escape(p['symbol'])}</code> [{html.escape(p['side'])}] "
                f"@ <code>{p['entry_price']:,.4f}</code> | SL: <code>{p['stop_loss']:,.4f}</code> | "
                f"TP: <code>{p['take_profit']:,.4f}</code>"
            )
        await self.send_telegram_message("\n".join(lines), chat_id, reply_markup=self._main_keyboard())

    def stop(self) -> None:
        self._stop_event.set()
