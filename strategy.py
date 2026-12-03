"""
Motor de señales estrictamente causal (cero look-ahead bias).

Incluye patrones cuantitativos auditados:
- SignalEngine: momentum_breakout / mean_reversion, VWAP diario causal,
  ADX(14), RVOL horario UTC, MTF estricto (1h), y filtro líder de BTC multi-vela
  + 1h/VWAP estilo NostalgiaForInfinity.
- MetaFilter: HMM de 2 estados (algoritmo Forward-only + filtro de persistencia de 3 velas),
  features ortogonales respecto a los disparadores, soporte para Regresión Logística L2
  o LightGBM muy regularizado, y Dissimilarity Index (DI) estilo FreqAI para detección OOD.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import pandas_ta as ta
from hmmlearn.hmm import GaussianHMM
from lightgbm import LGBMClassifier
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger(__name__)

StrategyName = Literal["mean_reversion", "momentum_breakout", "all"]
MetaModelKind = Literal["logreg", "lgbm"]


def parse_timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    """Convierte un timeframe estilo Binance ('1m', '5m', '15m', '1h', '4h', '1d') a Timedelta."""
    tf = timeframe.strip().lower()
    if tf.endswith("m"):
        return pd.Timedelta(minutes=int(tf[:-1]))
    if tf.endswith("h"):
        return pd.Timedelta(hours=int(tf[:-1]))
    if tf.endswith("d"):
        return pd.Timedelta(days=int(tf[:-1]))
    if tf.endswith("w"):
        return pd.Timedelta(weeks=int(tf[:-1]))
    raise ValueError(f"Timeframe no soportado: {timeframe}")


def compute_adx_causal(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    """Calcula ADX(14) de Wilder de forma estrictamente causal."""
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=close.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=close.index,
        dtype=float,
    )

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / float(length)
    atr = tr.ewm(alpha=alpha, min_periods=length, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=alpha, min_periods=length, adjust=False).mean() / atr.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=alpha, min_periods=length, adjust=False).mean() / atr.replace(0.0, np.nan))

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return dx.ewm(alpha=alpha, min_periods=length, adjust=False).mean()


def compute_tod_rvol_causal(volume: pd.Series, window_days: int = 20, min_periods: int = 5) -> pd.Series:
    """Relative Volume ajustado por hora del día UTC (estrictamente causal)."""
    if not isinstance(volume.index, pd.DatetimeIndex):
        ma = volume.shift(1).rolling(window=20, min_periods=5).median()
        return volume / ma.replace(0.0, np.nan)

    tod_median = volume.groupby(volume.index.hour).transform(
        lambda s: s.shift(1).rolling(window=window_days, min_periods=min_periods).median()
    )
    return volume / tod_median.replace(0.0, np.nan)


def compute_daily_vwap_causal(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """VWAP intradía acumulado por día UTC (100% causal vía cumsum diario)."""
    typical_price = (high + low + close) / 3.0
    tpv = typical_price * volume
    if not isinstance(close.index, pd.DatetimeIndex):
        return tpv.cumsum() / volume.cumsum().replace(0.0, np.nan)

    dates = close.index.normalize()
    cum_tpv = tpv.groupby(dates).cumsum()
    cum_vol = volume.groupby(dates).cumsum().replace(0.0, np.nan)
    return cum_tpv / cum_vol


def apply_persistence_filter_causal(raw_states: np.ndarray, min_bars: int = 3) -> np.ndarray:
    """
    Filtro de persistencia causal (estilo dineshstack/crypto_bot):
    solo cambia de régimen después de `min_bars` velas consecutivas confirmando el nuevo estado.
    Escanea estrictamente de 0..T-1 (cero look-ahead).
    """
    n = len(raw_states)
    if n == 0 or min_bars <= 1:
        return raw_states.copy()

    out = np.empty(n, dtype=raw_states.dtype)
    current = raw_states[0]
    out[0] = current
    pending = None
    pending_count = 0

    for i in range(1, n):
        s = raw_states[i]
        if s == current:
            pending = None
            pending_count = 0
        else:
            if s == pending:
                pending_count += 1
            else:
                pending = s
                pending_count = 1
            if pending_count >= min_bars:
                current = s
                pending = None
                pending_count = 0
        out[i] = current
    return out


@dataclass(frozen=True)
class TradingSignal:
    """Representa una señal de alerta generada al cierre de una vela."""

    timestamp: pd.Timestamp
    strategy: str
    signal_type: Literal["BUY", "SELL", "EXIT"]
    close_price: float
    stop_loss: float | None
    take_profit: float | None
    atr_14: float
    volatility_regime: str
    meta_probability: float
    notes: str
    mtf_trend: str = "N/A"
    max_hold_minutes: int = 45
    limit_entry_price: float | None = None
    dissimilarity_index: float = 0.0
    is_ood: bool = False


class MetaFilter:
    """
    Meta-filtro causal:
    - HMM de 2 estados de volatilidad (Forward-only + filtro de persistencia de 3 velas).
    - Clasificador regularizado (Regresión Logística L2 o LightGBM poco profundo) sobre
      features ortogonales a los disparadores de entrada.
    - Dissimilarity Index (DI) estilo FreqAI para detectar observaciones fuera de distribución (OOD).
    """

    ORTHOGONAL_COLS = (
        "vol_expansion",
        "vol_of_vol",
        "dist_vwap_atr",
        "ret_3_atr",
        "htf_ext_ema20_atr",
        "htf_ext_ema50_atr",
        "btc_rel_strength_3",
        "btc_corr_20",
        "hour_sin",
        "hour_cos",
    )

    def __init__(
        self,
        prob_threshold: float = 0.52,
        di_threshold: float = 2.5,
        hmm_persistence_bars: int = 3,
        model_type: MetaModelKind = "logreg",
        random_state: int = 42,
    ) -> None:
        self.prob_threshold = prob_threshold
        self.di_threshold = di_threshold
        self.hmm_persistence_bars = hmm_persistence_bars
        self.model_type: MetaModelKind = model_type
        self.random_state = random_state

        self.hmm = GaussianHMM(
            n_components=2,
            covariance_type="diag",
            n_iter=100,
            random_state=random_state,
        )
        self.scaler = RobustScaler()
        self.classifier = self._build_classifier(model_type, random_state)

        self.is_fitted: bool = False
        self.high_vol_state: int = 1
        self._hmm_mean: np.ndarray | None = None
        self._hmm_std: np.ndarray | None = None
        self._di_ref_points: np.ndarray | None = None
        self._di_mean_dist: float = 1.0

    @staticmethod
    def _build_classifier(model_type: MetaModelKind, random_state: int):
        if model_type == "lgbm":
            return LGBMClassifier(
                n_estimators=60,
                max_depth=2,
                num_leaves=4,
                learning_rate=0.05,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=random_state,
                verbose=-1,
            )
        return LogisticRegression(C=0.20, max_iter=1000, random_state=random_state)

    @staticmethod
    def build_causal_features(
        df: pd.DataFrame,
        htf_df: pd.DataFrame | None = None,
        btc_df: pd.DataFrame | None = None,
        symbol: str | None = None,
        ltf_timeframe: str = "5m",
        htf_timeframe: str = "1h",
    ) -> pd.DataFrame:
        """
        Construye features estrictamente causales y ortogonales respecto a los disparadores base.
        """
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)

        log_ret = np.log(close / close.shift(1))
        realized_vol_20 = log_ret.rolling(20, min_periods=20).std(ddof=0)

        tr = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
        atr_100 = tr.ewm(alpha=1.0 / 100.0, min_periods=30, adjust=False).mean()
        atr_pct = atr_14 / close.replace(0.0, np.nan)

        vol_expansion = atr_14 / atr_100.replace(0.0, np.nan)
        atr_pct_mean = atr_pct.rolling(20, min_periods=20).mean().replace(0.0, np.nan)
        vol_of_vol = (atr_pct.rolling(20, min_periods=20).std(ddof=0) / atr_pct_mean).fillna(0.0)

        vwap = compute_daily_vwap_causal(high, low, close, volume)
        dist_vwap_atr = (close - vwap) / atr_14.replace(0.0, np.nan)
        ret_3_atr = (close - close.shift(3)) / atr_14.replace(0.0, np.nan)

        # Extensión 1h estrictamente causal (solo velas HTF ya cerradas)
        htf_ext_ema20_atr = pd.Series(0.0, index=df.index, dtype=float)
        htf_ext_ema50_atr = pd.Series(0.0, index=df.index, dtype=float)
        if htf_df is not None and len(htf_df) >= 50 and isinstance(df.index, pd.DatetimeIndex):
            htf = htf_df.sort_index()
            hc = htf["close"].astype(float)
            e20 = hc.ewm(span=20, min_periods=20, adjust=False).mean()
            e50 = hc.ewm(span=50, min_periods=50, adjust=False).mean()

            ltf_delta = parse_timeframe_to_timedelta(ltf_timeframe)
            htf_delta = parse_timeframe_to_timedelta(htf_timeframe)
            ltf_f = pd.DataFrame({"ltf_open": df.index, "ltf_close": df.index + ltf_delta}).sort_values("ltf_close")
            htf_f = pd.DataFrame(
                {"htf_close": htf.index + htf_delta, "e20": e20.to_numpy(), "e50": e50.to_numpy()}
            ).sort_values("htf_close")
            merged = pd.merge_asof(ltf_f, htf_f, left_on="ltf_close", right_on="htf_close", direction="backward")
            merged = merged.set_index("ltf_open").reindex(df.index)
            htf_ext_ema20_atr = ((close - merged["e20"]) / atr_14.replace(0.0, np.nan)).fillna(0.0)
            htf_ext_ema50_atr = ((close - merged["e50"]) / atr_14.replace(0.0, np.nan)).fillna(0.0)

        # Fuerza relativa y correlación causal contra BTC
        btc_rel_strength_3 = pd.Series(0.0, index=df.index, dtype=float)
        btc_corr_20 = pd.Series(1.0, index=df.index, dtype=float)
        is_btc = (symbol or "").upper() == "BTC/USDT"
        if btc_df is not None and not btc_df.empty and not is_btc and isinstance(df.index, pd.DatetimeIndex):
            btc = btc_df.sort_index()
            bc = btc["close"].astype(float)
            b_ret1 = bc.pct_change().fillna(0.0)
            b_ret3 = bc.pct_change(3).fillna(0.0)

            ltf_f = pd.DataFrame({"ts": df.index}).sort_values("ts")
            btc_f = pd.DataFrame(
                {"btc_ts": btc.index, "b_ret1": b_ret1.to_numpy(), "b_ret3": b_ret3.to_numpy()}
            ).sort_values("btc_ts")
            aligned_btc = pd.merge_asof(ltf_f, btc_f, left_on="ts", right_on="btc_ts", direction="backward")
            aligned_btc = aligned_btc.set_index("ts").reindex(df.index)

            sym_ret3 = close.pct_change(3).fillna(0.0)
            btc_rel_strength_3 = (sym_ret3 - aligned_btc["b_ret3"].fillna(0.0)).clip(-0.1, 0.1)
            sym_ret1 = close.pct_change().fillna(0.0)
            btc_corr_20 = sym_ret1.rolling(20, min_periods=10).corr(aligned_btc["b_ret1"].fillna(0.0)).fillna(0.5)

        if isinstance(df.index, pd.DatetimeIndex):
            hours = df.index.hour.astype(float)
        else:
            hours = np.zeros(len(df), dtype=float)
        hour_sin = np.sin(2.0 * np.pi * hours / 24.0)
        hour_cos = np.cos(2.0 * np.pi * hours / 24.0)

        return pd.DataFrame(
            {
                "log_ret": log_ret,
                "realized_vol_20": realized_vol_20,
                "atr_pct": atr_pct,
                "vol_expansion": vol_expansion,
                "vol_of_vol": vol_of_vol,
                "dist_vwap_atr": dist_vwap_atr,
                "ret_3_atr": ret_3_atr,
                "htf_ext_ema20_atr": htf_ext_ema20_atr,
                "htf_ext_ema50_atr": htf_ext_ema50_atr,
                "btc_rel_strength_3": btc_rel_strength_3,
                "btc_corr_20": btc_corr_20,
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
            },
            index=df.index,
        )

    def _compute_hmm_state_probs(self, hmm_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve (high_vol_prob_array, persistent_is_high_vol_bool_array) causales."""
        hmm_probs = self._forward_filter_probs(hmm_scaled)
        high_vol_prob = hmm_probs[:, self.high_vol_state]
        raw_high = high_vol_prob >= 0.5
        persisted = apply_persistence_filter_causal(raw_high, min_bars=self.hmm_persistence_bars)
        return high_vol_prob, persisted

    def _compute_di_values(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Calcula el Dissimilarity Index (DI) estilo FreqAI:
        distancia euclidiana media a los k=5 vecinos más cercanos del set de entrenamiento
        dividida por la distancia media interna del set de entrenamiento.
        """
        if self._di_ref_points is None or len(self._di_ref_points) == 0 or len(X_scaled) == 0:
            return np.zeros(len(X_scaled), dtype=float)

        dists = cdist(X_scaled, self._di_ref_points, metric="euclidean")
        k = min(5, dists.shape[1])
        nearest_k = np.partition(dists, k - 1, axis=1)[:, :k]
        mean_k_dist = nearest_k.mean(axis=1)
        return mean_k_dist / max(self._di_mean_dist, 1e-6)

    def fit(self, train_df: pd.DataFrame, labels: pd.Series) -> "MetaFilter":
        features = self.build_causal_features(train_df)
        valid_mask = features.notna().all(axis=1) & labels.notna()
        return self.fit_features(features.loc[valid_mask], labels.loc[valid_mask].astype(int))

    def fit_features(self, clean_feat: pd.DataFrame, clean_labels: pd.Series) -> "MetaFilter":
        """Ajusta HMM, RobustScaler, Dissimilarity Index y Clasificador solo sobre entrenamiento."""
        valid_mask = clean_feat.notna().all(axis=1) & clean_labels.notna()
        clean_feat = clean_feat.loc[valid_mask]
        clean_labels = clean_labels.loc[valid_mask].astype(int)

        if len(clean_feat) < 40:
            raise ValueError("Se requieren al menos 40 filas válidas para entrenar MetaFilter.")

        hmm_inputs = clean_feat[["log_ret", "realized_vol_20", "atr_pct"]].to_numpy()
        self._hmm_mean = hmm_inputs.mean(axis=0)
        self._hmm_std = np.where(hmm_inputs.std(axis=0) > 1e-12, hmm_inputs.std(axis=0), 1.0)
        hmm_scaled = (hmm_inputs - self._hmm_mean) / self._hmm_std

        self.hmm.fit(hmm_scaled)
        self.high_vol_state = int(np.argmax(self.hmm.means_[:, 1]))
        high_vol_prob, _ = self._compute_hmm_state_probs(hmm_scaled)

        X_df = clean_feat[list(self.ORTHOGONAL_COLS)].copy()
        X_df["hmm_high_vol_prob"] = high_vol_prob
        X_scaled = self.scaler.fit_transform(X_df.to_numpy())
        X_scaled = np.clip(X_scaled, -8.0, 8.0)

        # Calibrar referencia del Dissimilarity Index dentro del set de entrenamiento (excluyendo cada punto)
        self._di_ref_points = X_scaled[:500].copy()
        pairwise = cdist(X_scaled, self._di_ref_points, metric="euclidean")
        k = min(6, pairwise.shape[1])
        nearest = np.partition(pairwise, k - 1, axis=1)[:, 1:k] if k > 1 else pairwise[:, :1]
        self._di_mean_dist = float(np.mean(nearest)) if nearest.size > 0 else 1.0
        if self._di_mean_dist < 1e-6:
            self._di_mean_dist = 1.0

        self.classifier = self._build_classifier(self.model_type, self.random_state)
        self.classifier.fit(X_scaled, clean_labels)
        self.is_fitted = True
        return self

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("No se puede guardar un MetaFilter sin entrenar.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "prob_threshold": self.prob_threshold,
                "di_threshold": self.di_threshold,
                "hmm_persistence_bars": self.hmm_persistence_bars,
                "model_type": self.model_type,
                "random_state": self.random_state,
                "hmm": self.hmm,
                "scaler": self.scaler,
                "classifier": self.classifier,
                "high_vol_state": self.high_vol_state,
                "hmm_mean": self._hmm_mean,
                "hmm_std": self._hmm_std,
                "di_ref_points": self._di_ref_points,
                "di_mean_dist": self._di_mean_dist,
            },
            target,
        )
        return target

    @classmethod
    def load_or_fallback(cls, path: str | Path | None, prob_threshold: float = 0.52) -> "MetaFilter":
        if path is None or str(path).strip() == "":
            return cls(prob_threshold=prob_threshold)
        model_path = Path(path)
        if not model_path.exists():
            logger.info("Modelo MetaFilter no encontrado en '%s'; usando fallback causal.", model_path)
            return cls(prob_threshold=prob_threshold)
        try:
            payload = joblib.load(model_path)
            instance = cls(
                prob_threshold=float(payload.get("prob_threshold", prob_threshold)),
                di_threshold=float(payload.get("di_threshold", 2.5)),
                hmm_persistence_bars=int(payload.get("hmm_persistence_bars", 3)),
                model_type=payload.get("model_type", "logreg"),
                random_state=int(payload.get("random_state", 42)),
            )
            instance.hmm = payload["hmm"]
            instance.scaler = payload["scaler"]
            instance.classifier = payload["classifier"]
            instance.high_vol_state = int(payload["high_vol_state"])
            instance._hmm_mean = payload["hmm_mean"]
            instance._hmm_std = payload["hmm_std"]
            instance._di_ref_points = payload.get("di_ref_points")
            instance._di_mean_dist = float(payload.get("di_mean_dist", 1.0))
            instance.is_fitted = True
            return instance
        except Exception as exc:
            logger.warning("No se pudo cargar MetaFilter desde '%s' (%s); fallback seguro.", model_path, exc)
            return cls(prob_threshold=prob_threshold)

    def _forward_filter_probs(self, X_scaled: np.ndarray) -> np.ndarray:
        """Algoritmo Forward puro (sin Backward) para inferencia estrictamente causal en HMM."""
        n_samples = X_scaled.shape[0]
        n_components = self.hmm.n_components
        if n_samples == 0:
            return np.empty((0, n_components), dtype=float)

        log_startprob = np.log(np.clip(self.hmm.startprob_, 1e-12, 1.0))
        log_transmat = np.log(np.clip(self.hmm.transmat_, 1e-12, 1.0))
        framelogprob = self.hmm._compute_log_likelihood(X_scaled)

        log_alpha = np.empty((n_samples, n_components), dtype=float)
        posteriors = np.empty((n_samples, n_components), dtype=float)

        log_alpha[0] = log_startprob + framelogprob[0]
        posteriors[0] = np.exp(log_alpha[0] - logsumexp(log_alpha[0]))

        for t in range(1, n_samples):
            for j in range(n_components):
                log_alpha[t, j] = logsumexp(log_alpha[t - 1] + log_transmat[:, j]) + framelogprob[t, j]
            posteriors[t] = np.exp(log_alpha[t] - logsumexp(log_alpha[t]))
        return posteriors

    def predict_causal(
        self,
        df: pd.DataFrame,
        htf_df: pd.DataFrame | None = None,
        btc_df: pd.DataFrame | None = None,
        symbol: str | None = None,
        ltf_timeframe: str = "5m",
        htf_timeframe: str = "1h",
    ) -> pd.DataFrame:
        """Devuelve `volatility_regime`, `meta_probability`, `di_value` e `is_ood` de forma causal."""
        features = self.build_causal_features(
            df,
            htf_df=htf_df,
            btc_df=btc_df,
            symbol=symbol,
            ltf_timeframe=ltf_timeframe,
            htf_timeframe=htf_timeframe,
        )
        out = pd.DataFrame(index=df.index)

        if not self.is_fitted or self._hmm_mean is None or self._hmm_std is None:
            atr_pct = features["atr_pct"]
            atr_median = atr_pct.shift(1).rolling(100, min_periods=20).median()
            raw_high = (atr_pct > (1.20 * atr_median)).fillna(False).to_numpy()
            persisted = apply_persistence_filter_causal(raw_high, min_bars=self.hmm_persistence_bars)
            out["volatility_regime"] = np.where(persisted, "Alta Volatilidad", "Baja Volatilidad")
            out["meta_probability"] = 1.0
            out["di_value"] = 0.0
            out["is_ood"] = False
            return out

        valid_mask = features.notna().all(axis=1)
        out["volatility_regime"] = "Baja Volatilidad"
        out["meta_probability"] = 1.0
        out["di_value"] = 0.0
        out["is_ood"] = False
        if not valid_mask.any():
            return out

        clean_feat = features.loc[valid_mask]
        hmm_inputs = clean_feat[["log_ret", "realized_vol_20", "atr_pct"]].to_numpy()
        hmm_scaled = (hmm_inputs - self._hmm_mean) / self._hmm_std
        high_vol_prob, persisted_high = self._compute_hmm_state_probs(hmm_scaled)

        X_df = clean_feat[list(self.ORTHOGONAL_COLS)].copy()
        X_df["hmm_high_vol_prob"] = high_vol_prob
        X_scaled = np.clip(self.scaler.transform(X_df.to_numpy()), -8.0, 8.0)

        proba = self.classifier.predict_proba(X_scaled)[:, 1]
        di_vals = self._compute_di_values(X_scaled)
        is_ood = di_vals > self.di_threshold

        out.loc[valid_mask, "volatility_regime"] = np.where(
            persisted_high, "Alta Volatilidad", "Baja Volatilidad"
        )
        out.loc[valid_mask, "meta_probability"] = proba
        out.loc[valid_mask, "di_value"] = di_vals
        out.loc[valid_mask, "is_ood"] = is_ood
        return out


class SignalEngine:
    """Motor de señales cuantitativas estrictamente causal."""

    def __init__(
        self,
        strategy: StrategyName = "all",
        breakout_period: int = 20,
        atr_sl_mult: float = 1.5,
        atr_tp_mult: float = 2.5,
        max_hold_minutes: int = 45,
        mr_max_adx: float = 28.0,
        mb_min_adx: float = 18.0,
        min_rvol_tod: float = 1.4,
        min_atr_pct: float = 0.0025,
        min_breakout_clv: float = 0.65,
        use_mtf_filter: bool = True,
        strict_mtf: bool = True,
        use_vwap_filter: bool = True,
        use_btc_filter: bool = True,
        session_utc_hours: tuple[int, int] | None = (7, 21),
        timeframe: str = "5m",
        htf_timeframe: str = "1h",
        use_meta_filter: bool = False,
        meta_filter: MetaFilter | None = None,
    ) -> None:
        if strategy not in ("mean_reversion", "momentum_breakout", "all"):
            raise ValueError(f"Estrategia no soportada: {strategy}")
        if not 10 <= breakout_period <= 20:
            raise ValueError("breakout_period debe estar entre 10 y 20 períodos.")

        self.strategy = strategy
        self.breakout_period = breakout_period
        self.atr_sl_mult = atr_sl_mult
        self.atr_tp_mult = atr_tp_mult
        self.max_hold_minutes = max_hold_minutes
        self.mr_max_adx = mr_max_adx
        self.mb_min_adx = mb_min_adx
        self.min_rvol_tod = min_rvol_tod
        self.min_atr_pct = min_atr_pct
        self.min_breakout_clv = min_breakout_clv
        self.use_mtf_filter = use_mtf_filter
        self.strict_mtf = strict_mtf
        self.use_vwap_filter = use_vwap_filter
        self.use_btc_filter = use_btc_filter
        self.session_utc_hours = session_utc_hours
        self.timeframe = timeframe
        self.htf_timeframe = htf_timeframe
        self.use_meta_filter = use_meta_filter
        self.meta_filter = meta_filter or MetaFilter()

    @staticmethod
    def align_htf_trend_causal(
        ltf_index: pd.DatetimeIndex,
        htf_df: pd.DataFrame,
        ltf_timeframe: str,
        htf_timeframe: str,
    ) -> pd.Series:
        """Alinea tendencia HTF usando exclusivamente velas HTF ya cerradas."""
        if htf_df.empty or len(htf_df) < 50:
            return pd.Series("Neutral", index=ltf_index, dtype="object")

        htf = htf_df.sort_index().copy()
        htf_close = htf["close"].astype(float)
        ema_20 = htf_close.ewm(span=20, min_periods=20, adjust=False).mean()
        ema_50 = htf_close.ewm(span=50, min_periods=50, adjust=False).mean()

        htf_trend = np.where(
            (htf_close > ema_50) & (ema_20 >= ema_50),
            "Alcista",
            np.where((htf_close < ema_50) & (ema_20 <= ema_50), "Bajista", "Neutral"),
        )

        ltf_delta = parse_timeframe_to_timedelta(ltf_timeframe)
        htf_delta = parse_timeframe_to_timedelta(htf_timeframe)

        ltf_frame = pd.DataFrame({"ltf_open": ltf_index, "ltf_close": ltf_index + ltf_delta}).sort_values("ltf_close")
        htf_frame = pd.DataFrame({"htf_close": htf.index + htf_delta, "mtf_trend": htf_trend}).sort_values("htf_close")

        aligned = pd.merge_asof(ltf_frame, htf_frame, left_on="ltf_close", right_on="htf_close", direction="backward")
        return aligned.set_index("ltf_open").reindex(ltf_index)["mtf_trend"].fillna("Neutral")

    @staticmethod
    def align_btc_regime_causal(
        target_index: pd.DatetimeIndex,
        btc_df: pd.DataFrame | None,
        btc_htf_df: pd.DataFrame | None = None,
        ltf_timeframe: str = "5m",
        htf_timeframe: str = "1h",
    ) -> tuple[pd.Series, pd.Series]:
        """
        Protección multi-timeframe estilo NostalgiaForInfinity para BTC:
        - Detecta caídas rápidas en 1 vela (-0.20%), 3 velas (-0.45%) y 6 velas (-0.75% flash-crash).
        - Evalúa si BTC perdió su VWAP diario y su EMA-20 en 1h (distribución).
        Devuelve (btc_buy_ok, btc_sell_ok) estrictamente causales.
        """
        if btc_df is None or btc_df.empty or not isinstance(target_index, pd.DatetimeIndex):
            trues = pd.Series(True, index=target_index, dtype=bool)
            return trues, trues

        btc = btc_df.sort_index().copy()
        bc = btc["close"].astype(float)
        bh = btc["high"].astype(float)
        bl = btc["low"].astype(float)
        bv = btc["volume"].astype(float)

        ret_1 = bc.pct_change().fillna(0.0)
        ret_3 = bc.pct_change(3).fillna(0.0)
        ret_6 = bc.pct_change(6).fillna(0.0)
        btc_vwap = compute_daily_vwap_causal(bh, bl, bc, bv)
        btc_below_vwap = (bc < btc_vwap).fillna(False)

        btc_1h_bear = pd.Series(False, index=btc.index, dtype=bool)
        if btc_htf_df is not None and len(btc_htf_df) >= 20:
            htf = btc_htf_df.sort_index()
            hc = htf["close"].astype(float)
            h_ema20 = hc.ewm(span=20, min_periods=20, adjust=False).mean()
            h_bear = (hc < h_ema20).to_numpy()
            ltf_delta = parse_timeframe_to_timedelta(ltf_timeframe)
            htf_delta = parse_timeframe_to_timedelta(htf_timeframe)
            lf = pd.DataFrame({"ltf_open": btc.index, "ltf_close": btc.index + ltf_delta}).sort_values("ltf_close")
            hf = pd.DataFrame({"htf_close": htf.index + htf_delta, "h_bear": h_bear}).sort_values("htf_close")
            m = pd.merge_asof(lf, hf, left_on="ltf_close", right_on="htf_close", direction="backward")
            btc_1h_bear = m.set_index("ltf_open").reindex(btc.index)["h_bear"].fillna(False)

        # Bloqueo estilo NFI: veto a compras en altcoins si BTC muestra caída súbita o distribución combinada
        flash_dump = (ret_1 < -0.0020) | (ret_3 < -0.0045) | (ret_6 < -0.0075)
        dist_regime = btc_below_vwap & btc_1h_bear & (ret_3 < -0.0015)
        raw_buy_ok = ~(flash_dump | dist_regime)

        flash_pump = (ret_1 > 0.0020) | (ret_3 > 0.0045) | (ret_6 > 0.0075)
        raw_sell_ok = ~flash_pump

        left = pd.DataFrame({"ts": target_index}).sort_values("ts")
        right = pd.DataFrame(
            {"btc_ts": btc.index, "buy_ok": raw_buy_ok.to_numpy(), "sell_ok": raw_sell_ok.to_numpy()}
        ).sort_values("btc_ts")
        merged = pd.merge_asof(left, right, left_on="ts", right_on="btc_ts", direction="backward").set_index("ts")
        merged = merged.reindex(target_index)
        return merged["buy_ok"].fillna(True).astype(bool), merged["sell_ok"].fillna(True).astype(bool)

    def compute_indicators(
        self,
        df: pd.DataFrame,
        htf_df: pd.DataFrame | None = None,
        btc_df: pd.DataFrame | None = None,
        btc_htf_df: pd.DataFrame | None = None,
        symbol: str | None = None,
    ) -> pd.DataFrame:
        """Calcula todos los indicadores técnicos de forma estrictamente causal."""
        if df.empty:
            return df.copy()

        data = df.copy()
        open_ = data["open"].astype(float)
        close = data["close"].astype(float)
        high = data["high"].astype(float)
        low = data["low"].astype(float)
        volume = data["volume"].astype(float)

        data["rsi_2"] = ta.rsi(close, length=2)
        data["sma_5"] = close.rolling(window=5, min_periods=5).mean()
        data["sma_200"] = close.rolling(window=200, min_periods=200).mean()
        data["vwap"] = compute_daily_vwap_causal(high, low, close, volume)

        bb_mid = close.rolling(window=20, min_periods=20).mean()
        bb_std = close.rolling(window=20, min_periods=20).std(ddof=0)
        data["bb_mid"] = bb_mid
        data["bb_upper"] = bb_mid + 2.0 * bb_std
        data["bb_lower"] = bb_mid - 2.0 * bb_std
        data["bb_bandwidth"] = (data["bb_upper"] - data["bb_lower"]) / bb_mid.replace(0.0, np.nan)
        bb_bw_q20 = data["bb_bandwidth"].shift(1).rolling(window=120, min_periods=30).quantile(0.20)
        data["bb_squeeze"] = (data["bb_bandwidth"] <= bb_bw_q20).fillna(False)

        data["prev_high_max"] = (
            high.shift(1).rolling(window=self.breakout_period, min_periods=self.breakout_period).max()
        )
        data["prev_low_min"] = (
            low.shift(1).rolling(window=self.breakout_period, min_periods=self.breakout_period).min()
        )
        data["vol_ma_20"] = volume.shift(1).rolling(window=20, min_periods=20).mean()
        data["rvol_tod"] = compute_tod_rvol_causal(volume)
        rvol_ok = data["rvol_tod"].isna() | (data["rvol_tod"] >= self.min_rvol_tod)
        data["vol_spike"] = (volume > (2.5 * data["vol_ma_20"])) & rvol_ok

        data["adx_14"] = compute_adx_causal(high, low, close, length=14)
        tr = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        data["atr_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

        if self.use_mtf_filter and htf_df is not None and isinstance(data.index, pd.DatetimeIndex):
            data["mtf_trend"] = self.align_htf_trend_causal(data.index, htf_df, self.timeframe, self.htf_timeframe)
        else:
            data["mtf_trend"] = "Neutral"

        is_btc = (symbol or "").upper() == "BTC/USDT"
        if self.use_btc_filter and btc_df is not None and not is_btc and isinstance(data.index, pd.DatetimeIndex):
            btc_buy_ok, btc_sell_ok = self.align_btc_regime_causal(
                data.index,
                btc_df,
                btc_htf_df=btc_htf_df,
                ltf_timeframe=self.timeframe,
                htf_timeframe=self.htf_timeframe,
            )
        else:
            btc_buy_ok = pd.Series(True, index=data.index)
            btc_sell_ok = pd.Series(True, index=data.index)

        if self.session_utc_hours is not None and isinstance(data.index, pd.DatetimeIndex):
            h_start, h_end = self.session_utc_hours
            hours = data.index.hour
            session_ok = pd.Series((hours >= h_start) & (hours <= h_end), index=data.index)
        else:
            session_ok = pd.Series(True, index=data.index)

        meta_df = self.meta_filter.predict_causal(
            data,
            htf_df=htf_df,
            btc_df=btc_df,
            symbol=symbol,
            ltf_timeframe=self.timeframe,
            htf_timeframe=self.htf_timeframe,
        )
        data["volatility_regime"] = meta_df["volatility_regime"]
        data["meta_probability"] = meta_df["meta_probability"]
        data["di_value"] = meta_df["di_value"]
        data["is_ood"] = meta_df["is_ood"]

        atr_pct = data["atr_14"] / close.replace(0.0, np.nan)
        econ_viable = atr_pct >= self.min_atr_pct
        valid_bar = (close > 0.0) & (volume > 0.0) & econ_viable.fillna(False) & session_ok

        mr_adx_ok = data["adx_14"].isna() | (data["adx_14"] < self.mr_max_adx)
        mb_adx_ok = data["adx_14"].isna() | (data["adx_14"] >= self.mb_min_adx)

        candle_range = (high - low).replace(0.0, np.nan)
        clv = ((close - low) / candle_range).fillna(0.5)
        bull_confirm = (close > open_) & (clv >= 0.55)
        bear_confirm = (close < open_) & (clv <= 0.45)

        if self.use_mtf_filter and self.strict_mtf and htf_df is not None and len(htf_df) >= 50:
            mtf_buy_ok = data["mtf_trend"] == "Alcista"
            mtf_sell_ok = data["mtf_trend"] == "Bajista"
        else:
            mtf_buy_ok = data["mtf_trend"] != "Bajista"
            mtf_sell_ok = data["mtf_trend"] != "Alcista"

        vwap_buy_ok = (close > data["vwap"]) if self.use_vwap_filter else pd.Series(True, index=data.index)
        vwap_sell_ok = (close < data["vwap"]) if self.use_vwap_filter else pd.Series(True, index=data.index)

        rsi_buy = (
            valid_bar
            & mr_adx_ok
            & mtf_buy_ok
            & btc_buy_ok
            & bull_confirm
            & ((data["rsi_2"] < 10.0) | (data["rsi_2"].shift(1) < 5.0))
            & (close > data["sma_200"])
        )
        sma5_exit = (close > data["sma_5"]) & (close.shift(1) <= data["sma_5"].shift(1))

        not_squeeze = ~data["bb_squeeze"].fillna(False)
        bb_reentry_buy = (
            valid_bar
            & mr_adx_ok
            & mtf_buy_ok
            & btc_buy_ok
            & bull_confirm
            & (close.shift(1) < data["bb_lower"].shift(1))
            & (close >= data["bb_lower"])
            & not_squeeze
        )
        bb_reentry_sell = (
            valid_bar
            & mr_adx_ok
            & mtf_sell_ok
            & btc_sell_ok
            & bear_confirm
            & (close.shift(1) > data["bb_upper"].shift(1))
            & (close <= data["bb_upper"])
            & not_squeeze
        )

        mom_buy = (
            valid_bar
            & mb_adx_ok
            & mtf_buy_ok
            & vwap_buy_ok
            & btc_buy_ok
            & (close > data["prev_high_max"])
            & (clv >= self.min_breakout_clv)
            & data["vol_spike"]
        )
        mom_sell = (
            valid_bar
            & mb_adx_ok
            & mtf_sell_ok
            & vwap_sell_ok
            & btc_sell_ok
            & (close < data["prev_low_min"])
            & (clv <= (1.0 - self.min_breakout_clv))
            & data["vol_spike"]
        )

        signal_type = pd.Series(None, index=data.index, dtype="object")
        signal_strategy = pd.Series(None, index=data.index, dtype="object")
        signal_notes = pd.Series("", index=data.index, dtype="object")

        if self.strategy in ("mean_reversion", "all"):
            mr_buy_mask = rsi_buy | bb_reentry_buy
            mr_sell_mask = bb_reentry_sell & (~mr_buy_mask)
            mr_exit_mask = sma5_exit & (~mr_buy_mask) & (~mr_sell_mask)

            signal_type = np.where(mr_buy_mask, "BUY", signal_type)
            signal_strategy = np.where(mr_buy_mask, "mean_reversion", signal_strategy)
            signal_notes = np.where(
                rsi_buy & bb_reentry_buy,
                "Rebote confirmado RSI-2 + Reentrada BB(20,2) [HTF+ADX+Sesión]",
                np.where(
                    rsi_buy,
                    "Rebote confirmado RSI-2 (>SMA200) [HTF+ADX+Sesión]",
                    np.where(bb_reentry_buy, "Reentrada alcista confirmada BB(20,2)", signal_notes),
                ),
            )

            signal_type = np.where(mr_sell_mask, "SELL", signal_type)
            signal_strategy = np.where(mr_sell_mask, "mean_reversion", signal_strategy)
            signal_notes = np.where(mr_sell_mask, "Reentrada bajista confirmada BB(20,2)", signal_notes)

            signal_type = np.where(mr_exit_mask, "EXIT", signal_type)
            signal_strategy = np.where(mr_exit_mask, "mean_reversion", signal_strategy)
            signal_notes = np.where(mr_exit_mask, "Salida por cruce alcista de SMA-5", signal_notes)

        if self.strategy in ("momentum_breakout", "all"):
            no_sig = pd.isna(signal_type)
            mb_buy_mask = mom_buy & no_sig
            mb_sell_mask = mom_sell & no_sig & (~mb_buy_mask)

            signal_type = np.where(mb_buy_mask, "BUY", signal_type)
            signal_strategy = np.where(mb_buy_mask, "momentum_breakout", signal_strategy)
            signal_notes = np.where(
                mb_buy_mask,
                f"Ruptura MAX({self.breakout_period}) > VWAP + Vol/RVOL + HTF",
                signal_notes,
            )

            signal_type = np.where(mb_sell_mask, "SELL", signal_type)
            signal_strategy = np.where(mb_sell_mask, "momentum_breakout", signal_strategy)
            signal_notes = np.where(
                mb_sell_mask,
                f"Ruptura MIN({self.breakout_period}) < VWAP + Vol/RVOL + HTF",
                signal_notes,
            )

        if self.use_meta_filter and self.meta_filter.is_fitted:
            pass_prob = data["meta_probability"] >= self.meta_filter.prob_threshold
            not_ood = ~data["is_ood"].fillna(False)
            pass_filter = pass_prob & not_ood
            block_mask = pd.Series(signal_type).isin(["BUY", "SELL"]).to_numpy() & (~pass_filter.to_numpy())
            signal_type = np.where(block_mask, None, signal_type)
            signal_strategy = np.where(block_mask, None, signal_strategy)
            signal_notes = np.where(block_mask, "", signal_notes)

        data["signal_type"] = signal_type
        data["signal_strategy"] = signal_strategy
        data["signal_notes"] = signal_notes
        return data

    def evaluate_latest(
        self,
        df: pd.DataFrame,
        htf_df: pd.DataFrame | None = None,
        btc_df: pd.DataFrame | None = None,
        btc_htf_df: pd.DataFrame | None = None,
        symbol: str | None = None,
    ) -> TradingSignal | None:
        if df.empty:
            return None

        enriched = self.compute_indicators(
            df,
            htf_df=htf_df,
            btc_df=btc_df,
            btc_htf_df=btc_htf_df,
            symbol=symbol,
        )
        last = enriched.iloc[-1]
        sig_type = last["signal_type"]

        if sig_type not in ("BUY", "SELL", "EXIT"):
            return None

        close_price = float(last["close"])
        atr_14 = float(last["atr_14"]) if pd.notna(last["atr_14"]) else 0.0

        stop_loss: float | None = None
        take_profit: float | None = None
        limit_entry_price: float | None = None
        if atr_14 > 0.0:
            if sig_type == "BUY":
                stop_loss = close_price - self.atr_sl_mult * atr_14
                take_profit = close_price + self.atr_tp_mult * atr_14
                limit_entry_price = close_price - 0.20 * atr_14
            elif sig_type == "SELL":
                stop_loss = close_price + self.atr_sl_mult * atr_14
                take_profit = close_price - self.atr_tp_mult * atr_14
                limit_entry_price = close_price + 0.20 * atr_14

        ts = enriched.index[-1]
        if not isinstance(ts, pd.Timestamp):
            ts = pd.Timestamp(ts)

        return TradingSignal(
            timestamp=ts,
            strategy=str(last["signal_strategy"]),
            signal_type=sig_type,
            close_price=close_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr_14=atr_14,
            volatility_regime=str(last["volatility_regime"]),
            meta_probability=float(last["meta_probability"]),
            notes=str(last["signal_notes"]),
            mtf_trend=str(last.get("mtf_trend", "Neutral")),
            max_hold_minutes=self.max_hold_minutes,
            limit_entry_price=limit_entry_price,
            dissimilarity_index=float(last.get("di_value", 0.0)),
            is_ood=bool(last.get("is_ood", False)),
        )
