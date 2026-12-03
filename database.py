"""
Módulo de persistencia en SQLite para historial de señales, control de cooldown
y Paper Trading Ledger (posiciones virtuales y métricas en tiempo real).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiosqlite


class Database:
    """Gestiona almacenamiento asíncrono en SQLite para señales, cooldowns y posiciones virtuales."""

    def __init__(self, db_path: str | Path = "alerts.db") -> None:
        self.db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def init_db(self) -> None:
        """Inicializa la conexión y crea las tablas si no existen."""
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signals_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                close_price REAL NOT NULL,
                stop_loss REAL,
                take_profit REAL,
                atr_14 REAL,
                volatility_regime TEXT,
                meta_probability REAL,
                obi_top5 REAL,
                spread_bps REAL,
                notes TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        c_sig = await self._conn.execute("PRAGMA table_info(signals_history)")
        sig_cols = {row[1] for row in await c_sig.fetchall()}
        await c_sig.close()
        if "obi_top5" not in sig_cols:
            await self._conn.execute("ALTER TABLE signals_history ADD COLUMN obi_top5 REAL;")
        if "spread_bps" not in sig_cols:
            await self._conn.execute("ALTER TABLE signals_history ADD COLUMN spread_bps REAL;")
        await self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_signals_created_at
            ON signals_history (created_at DESC);
            """
        )
        await self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_signals_dedup
            ON signals_history (symbol, strategy, timestamp);
            """
        )
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cooldowns (
                symbol TEXT NOT NULL,
                strategy TEXT NOT NULL,
                last_alert_at TEXT NOT NULL,
                PRIMARY KEY (symbol, strategy)
            );
            """
        )
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS virtual_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                strategy TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                atr_14 REAL NOT NULL,
                opened_at TEXT NOT NULL,
                max_hold_until TEXT NOT NULL,
                breakeven_armed INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                exit_price REAL,
                closed_at TEXT,
                pnl_pct REAL,
                r_multiple REAL
            );
            """
        )
        # Migración segura si la tabla ya existía sin breakeven_armed
        cursor = await conn_exec_pragma(self._conn) if False else await self._conn.execute("PRAGMA table_info(virtual_positions)")
        cols = {row[1] for row in await cursor.fetchall()}
        await cursor.close()
        if "breakeven_armed" not in cols:
            await self._conn.execute("ALTER TABLE virtual_positions ADD COLUMN breakeven_armed INTEGER NOT NULL DEFAULT 0;")
        await self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_vp_status_symbol
            ON virtual_positions (status, symbol);
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        """Cierra la conexión SQLite de forma segura."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("La base de datos no ha sido inicializada. Llama a init_db() primero.")
        return self._conn

    @staticmethod
    def _parse_iso_utc(raw: str) -> datetime:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    async def is_on_cooldown(
        self,
        symbol: str,
        strategy: str,
        cooldown_minutes: int,
        now: datetime | None = None,
    ) -> bool:
        """Verifica si (symbol, strategy) está dentro del período de enfriamiento."""
        if cooldown_minutes <= 0:
            return False

        conn = self._require_conn()
        current_time = now or datetime.now(timezone.utc)

        async with self._lock:
            cursor = await conn.execute(
                "SELECT last_alert_at FROM cooldowns WHERE symbol = ? AND strategy = ?",
                (symbol, strategy),
            )
            row = await cursor.fetchone()
            await cursor.close()

        if row is None:
            return False

        last_alert = self._parse_iso_utc(row["last_alert_at"])
        return (current_time - last_alert) < timedelta(minutes=cooldown_minutes)

    async def was_candle_signaled(self, symbol: str, strategy: str, timestamp: str) -> bool:
        """Evita emitir dos veces la misma señal para una misma vela cerrada."""
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                "SELECT 1 FROM signals_history WHERE symbol = ? AND strategy = ? AND timestamp = ? LIMIT 1",
                (symbol, strategy, str(timestamp)),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return row is not None

    async def count_recent_correlated_signals(
        self,
        signal_type: str,
        window_minutes: int = 15,
        now: datetime | None = None,
    ) -> int:
        """Cuenta señales en la misma dirección emitidas recientemente para throttling de correlación."""
        if signal_type not in ("BUY", "SELL"):
            return 0
        conn = self._require_conn()
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(minutes=window_minutes)
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM signals_history
                WHERE signal_type = ? AND created_at >= ?
                """,
                (signal_type, cutoff.isoformat()),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return int(row["cnt"]) if row else 0

    async def record_signal(
        self,
        signal_data: dict[str, Any],
        update_cooldown: bool = True,
        now: datetime | None = None,
    ) -> int:
        """Guarda una señal en signals_history y opcionalmente actualiza su cooldown."""
        conn = self._require_conn()
        current_time = (now or datetime.now(timezone.utc)).isoformat()

        async with self._lock:
            cursor = await conn.execute(
                """
                INSERT INTO signals_history (
                    timestamp, symbol, timeframe, strategy, signal_type,
                    close_price, stop_loss, take_profit, atr_14,
                    volatility_regime, meta_probability, obi_top5, spread_bps,
                    notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(signal_data["timestamp"]),
                    signal_data["symbol"],
                    signal_data["timeframe"],
                    signal_data["strategy"],
                    signal_data["signal_type"],
                    float(signal_data["close_price"]),
                    signal_data.get("stop_loss"),
                    signal_data.get("take_profit"),
                    signal_data.get("atr_14"),
                    signal_data.get("volatility_regime"),
                    signal_data.get("meta_probability"),
                    signal_data.get("obi_top5"),
                    signal_data.get("spread_bps"),
                    signal_data.get("notes"),
                    current_time,
                ),
            )
            row_id = cursor.lastrowid or 0

            if update_cooldown:
                await conn.execute(
                    """
                    INSERT INTO cooldowns (symbol, strategy, last_alert_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(symbol, strategy) DO UPDATE SET
                        last_alert_at = excluded.last_alert_at
                    """,
                    (signal_data["symbol"], signal_data["strategy"], current_time),
                )

            await conn.commit()
            return row_id

    async def has_open_position(self, symbol: str, strategy: str | None = None) -> bool:
        """Indica si existe alguna posición virtual abierta para el símbolo (y estrategia opcional)."""
        conn = self._require_conn()
        async with self._lock:
            if strategy:
                cursor = await conn.execute(
                    "SELECT 1 FROM virtual_positions WHERE status = 'OPEN' AND symbol = ? AND strategy = ? LIMIT 1",
                    (symbol, strategy),
                )
            else:
                cursor = await conn.execute(
                    "SELECT 1 FROM virtual_positions WHERE status = 'OPEN' AND symbol = ? LIMIT 1",
                    (symbol,),
                )
            row = await cursor.fetchone()
            await cursor.close()
        return row is not None

    async def open_virtual_position(
        self,
        symbol: str,
        timeframe: str,
        strategy: str,
        side: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        atr_14: float,
        opened_at: datetime,
        max_hold_minutes: int = 45,
    ) -> int:
        """Registra una nueva posición virtual para seguimiento de Paper Trading."""
        conn = self._require_conn()
        if opened_at.tzinfo is None:
            opened_at = opened_at.replace(tzinfo=timezone.utc)
        max_hold_until = opened_at + timedelta(minutes=max_hold_minutes)

        async with self._lock:
            cursor = await conn.execute(
                """
                INSERT INTO virtual_positions (
                    symbol, timeframe, strategy, side, entry_price,
                    stop_loss, take_profit, atr_14, opened_at, max_hold_until, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (
                    symbol,
                    timeframe,
                    strategy,
                    side,
                    float(entry_price),
                    float(stop_loss),
                    float(take_profit),
                    float(atr_14),
                    opened_at.isoformat(),
                    max_hold_until.isoformat(),
                ),
            )
            await conn.commit()
            return cursor.lastrowid or 0

    async def get_open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Lista posiciones virtuales abiertas."""
        conn = self._require_conn()
        async with self._lock:
            if symbol:
                cursor = await conn.execute(
                    "SELECT * FROM virtual_positions WHERE status = 'OPEN' AND symbol = ? ORDER BY id DESC",
                    (symbol,),
                )
            else:
                cursor = await conn.execute(
                    "SELECT * FROM virtual_positions WHERE status = 'OPEN' ORDER BY id DESC"
                )
            rows = await cursor.fetchall()
            await cursor.close()
        return [dict(r) for r in rows]

    async def evaluate_open_positions(
        self,
        symbol: str,
        high: float,
        low: float,
        close: float,
        candle_close_time: datetime,
        exit_signal: bool = False,
        round_trip_fee_pct: float = 0.002,
        be_trigger_atr: float = 1.2,
        use_trailing_stop: bool = True,
        trail_atr_mult: float = 1.0,
    ) -> list[dict[str, Any]]:
        """
        Evalúa posiciones virtuales abiertas al cierre de una vela (criterio conservador: SL antes que TP).
        Soporta Break-Even (+1.0x ATR) y Trailing Stop móvil.
        """
        conn = self._require_conn()
        if candle_close_time.tzinfo is None:
            candle_close_time = candle_close_time.replace(tzinfo=timezone.utc)

        closed_events: list[dict[str, Any]] = []

        async with self._lock:
            cursor = await conn.execute(
                "SELECT * FROM virtual_positions WHERE status = 'OPEN' AND symbol = ?",
                (symbol,),
            )
            open_rows = [dict(r) for r in await cursor.fetchall()]
            await cursor.close()

            for pos in open_rows:
                opened_at = self._parse_iso_utc(pos["opened_at"])
                if candle_close_time <= opened_at:
                    continue

                max_hold_until = self._parse_iso_utc(pos["max_hold_until"])
                side = pos["side"]
                entry = float(pos["entry_price"])
                sl = float(pos["stop_loss"])
                tp = float(pos["take_profit"])
                atr_14 = float(pos["atr_14"])
                be_armed = bool(pos.get("breakeven_armed", 0))

                new_status: str | None = None
                exit_price: float | None = None

                if side == "BUY":
                    be_floor = entry * (1.0 + round_trip_fee_pct)
                    if low <= sl:
                        if be_armed:
                            new_status = "CLOSED_TRAIL" if sl > be_floor + 1e-9 else "CLOSED_BE"
                        else:
                            new_status = "CLOSED_SL"
                        exit_price = sl
                    elif high >= tp:
                        new_status, exit_price = "CLOSED_TP", tp
                    elif exit_signal and pos["strategy"] == "mean_reversion" and close >= entry * (1.0 + round_trip_fee_pct):
                        new_status, exit_price = "CLOSED_EXIT", close
                    elif candle_close_time >= max_hold_until:
                        new_status, exit_price = "CLOSED_TIMEOUT", close
                    elif atr_14 > 0.0 and high >= entry + be_trigger_atr * atr_14:
                        trail_sl = (high - trail_atr_mult * atr_14) if use_trailing_stop else be_floor
                        candidate_sl = max(be_floor, trail_sl)
                        if (not be_armed) or (candidate_sl > sl):
                            await conn.execute(
                                "UPDATE virtual_positions SET stop_loss = ?, breakeven_armed = 1 WHERE id = ?",
                                (candidate_sl, pos["id"]),
                            )
                elif side == "SELL":
                    be_ceil = entry * (1.0 - round_trip_fee_pct)
                    if high >= sl:
                        if be_armed:
                            new_status = "CLOSED_TRAIL" if sl < be_ceil - 1e-9 else "CLOSED_BE"
                        else:
                            new_status = "CLOSED_SL"
                        exit_price = sl
                    elif low <= tp:
                        new_status, exit_price = "CLOSED_TP", tp
                    elif candle_close_time >= max_hold_until:
                        new_status, exit_price = "CLOSED_TIMEOUT", close
                    elif atr_14 > 0.0 and low <= entry - be_trigger_atr * atr_14:
                        trail_sl = (low + trail_atr_mult * atr_14) if use_trailing_stop else be_ceil
                        candidate_sl = min(be_ceil, trail_sl)
                        if (not be_armed) or (candidate_sl < sl):
                            await conn.execute(
                                "UPDATE virtual_positions SET stop_loss = ?, breakeven_armed = 1 WHERE id = ?",
                                (candidate_sl, pos["id"]),
                            )

                if new_status is None or exit_price is None:
                    continue

                raw_ret = ((exit_price - entry) / entry) if side == "BUY" else ((entry - exit_price) / entry)
                net_pnl_pct = (raw_ret - round_trip_fee_pct) * 100.0
                risk = abs(entry - sl)
                r_mult = ((exit_price - entry) / risk) if side == "BUY" else ((entry - exit_price) / risk)
                r_mult = r_mult if risk > 1e-12 else 0.0

                await conn.execute(
                    """
                    UPDATE virtual_positions
                    SET status = ?, exit_price = ?, closed_at = ?, pnl_pct = ?, r_multiple = ?
                    WHERE id = ?
                    """,
                    (
                        new_status,
                        exit_price,
                        candle_close_time.isoformat(),
                        net_pnl_pct,
                        r_mult,
                        pos["id"],
                    ),
                )
                hold_min = max(0.0, (candle_close_time - opened_at).total_seconds() / 60.0)
                closed_events.append(
                    {
                        **pos,
                        "status": new_status,
                        "exit_price": exit_price,
                        "closed_at": candle_close_time.isoformat(),
                        "pnl_pct": net_pnl_pct,
                        "r_multiple": r_mult,
                        "hold_minutes": hold_min,
                    }
                )

            if closed_events or open_rows:
                await conn.commit()

        return closed_events

    async def get_performance_metrics(self) -> dict[str, Any]:
        """Calcula métricas acumuladas de Paper Trading sobre posiciones virtuales."""
        conn = self._require_conn()
        async with self._lock:
            c_open = await conn.execute("SELECT COUNT(*) AS cnt FROM virtual_positions WHERE status = 'OPEN'")
            open_cnt = int((await c_open.fetchone())["cnt"])
            await c_open.close()

            c_closed = await conn.execute(
                "SELECT pnl_pct, r_multiple, opened_at, closed_at FROM virtual_positions WHERE status != 'OPEN'"
            )
            rows = [dict(r) for r in await c_closed.fetchall()]
            await c_closed.close()

        closed_cnt = len(rows)
        if closed_cnt == 0:
            return {
                "open_count": open_cnt,
                "closed_count": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "expectancy_r": 0.0,
                "total_pnl_pct": 0.0,
                "avg_hold_minutes": 0.0,
            }

        pnls = [float(r["pnl_pct"] or 0.0) for r in rows]
        r_mults = [float(r["r_multiple"] or 0.0) for r in rows]
        wins = sum(1 for p in pnls if p > 0.0)
        losses = closed_cnt - wins
        gross_profit = sum(p for p in pnls if p > 0.0)
        gross_loss = abs(sum(p for p in pnls if p < 0.0))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_profit > 0 else 0.0)

        durations = [
            max(0.0, (self._parse_iso_utc(r["closed_at"]) - self._parse_iso_utc(r["opened_at"])).total_seconds() / 60.0)
            for r in rows
            if r["closed_at"] and r["opened_at"]
        ]

        return {
            "open_count": open_cnt,
            "closed_count": closed_cnt,
            "wins": wins,
            "losses": losses,
            "win_rate": (wins / closed_cnt) * 100.0,
            "profit_factor": profit_factor,
            "expectancy_r": sum(r_mults) / closed_cnt,
            "total_pnl_pct": sum(pnls),
            "avg_hold_minutes": (sum(durations) / len(durations)) if durations else 0.0,
        }

    async def get_daily_summary(self, date_utc: datetime | None = None) -> dict[str, Any]:
        """Devuelve el resumen del día UTC: alertas enviadas y cómo terminaron los trades."""
        target = date_utc or datetime.now(timezone.utc)
        day_prefix = target.strftime("%Y-%m-%d")
        conn = self._require_conn()

        async with self._lock:
            c_sig = await conn.execute(
                "SELECT COUNT(*) AS cnt FROM signals_history WHERE created_at LIKE ?",
                (f"{day_prefix}%",),
            )
            signals_cnt = int((await c_sig.fetchone())["cnt"])
            await c_sig.close()

            c_closed = await conn.execute(
                "SELECT status, pnl_pct, r_multiple FROM virtual_positions WHERE status != 'OPEN' AND closed_at LIKE ?",
                (f"{day_prefix}%",),
            )
            closed_rows = [dict(r) for r in await c_closed.fetchall()]
            await c_closed.close()

            c_open = await conn.execute("SELECT COUNT(*) AS cnt FROM virtual_positions WHERE status = 'OPEN'")
            open_cnt = int((await c_open.fetchone())["cnt"])
            await c_open.close()

        closed_cnt = len(closed_rows)
        wins = sum(1 for r in closed_rows if float(r["pnl_pct"] or 0.0) > 0.0)
        breakevens = sum(1 for r in closed_rows if r["status"] == "CLOSED_BE")
        losses = sum(1 for r in closed_rows if float(r["pnl_pct"] or 0.0) < 0.0 and r["status"] != "CLOSED_BE")
        total_pnl = sum(float(r["pnl_pct"] or 0.0) for r in closed_rows)
        avg_r = (sum(float(r["r_multiple"] or 0.0) for r in closed_rows) / closed_cnt) if closed_cnt else 0.0

        return {
            "date": day_prefix,
            "signals_count": signals_cnt,
            "closed_count": closed_cnt,
            "open_count": open_cnt,
            "wins": wins,
            "breakevens": breakevens,
            "losses": losses,
            "win_rate": (wins / closed_cnt) * 100.0 if closed_cnt else 0.0,
            "total_pnl_pct": total_pnl,
            "avg_r": avg_r,
        }

    async def get_recent_history(self, limit: int = 10) -> list[dict[str, Any]]:
        """Devuelve las últimas `limit` señales emitidas ordenadas de más reciente a más antigua."""
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT id, timestamp, symbol, timeframe, strategy, signal_type,
                       close_price, stop_loss, take_profit, atr_14,
                       volatility_regime, meta_probability, obi_top5, spread_bps,
                       notes, created_at
                FROM signals_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cursor.fetchall()
            await cursor.close()
        return [dict(row) for row in rows]

    async def get_total_signals_count(self) -> int:
        """Devuelve el total de señales almacenadas."""
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute("SELECT COUNT(*) AS cnt FROM signals_history")
            row = await cursor.fetchone()
            await cursor.close()
        return int(row["cnt"]) if row else 0
