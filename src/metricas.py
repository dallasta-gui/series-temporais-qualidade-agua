"""Métricas de reconstrução (validação da imputação) e de previsão."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# ── Métricas de forma e direção (comuns às duas avaliações) ───────────────────
def da(obs, pred) -> float:
    """Acurácia direcional (DA): só os passos em que a série observada varia."""
    d_obs, d_pred = np.diff(obs), np.diff(pred)
    mask = d_obs != 0
    return float(np.mean(np.sign(d_obs[mask]) == np.sign(d_pred[mask]))) if mask.any() else np.nan


def mda(obs, pred) -> float:
    """Acurácia direcional média (MDA): todos os passos."""
    d_obs, d_pred = np.diff(obs), np.diff(pred)
    return float(np.mean(np.sign(d_obs) == np.sign(d_pred))) if len(d_obs) else np.nan


def maed(obs, pred) -> float:
    """Erro absoluto médio nas primeiras diferenças (MAED), na unidade da variável."""
    return float(np.mean(np.abs(np.diff(obs) - np.diff(pred)))) if len(obs) >= 2 else np.nan


def ce_trend(obs, pred, eps: float = 1e-9) -> float:
    """Entropia cruzada das tendências quantizadas (queda / estável / subida).
    O limiar de "estável" é o percentil 90 de |Δ| da série observada."""
    d_obs, d_pred = np.diff(obs), np.diff(pred)
    if len(d_obs) == 0:
        return np.nan
    nz = d_obs[d_obs != 0]
    lim = float(np.percentile(np.abs(nz), 90)) if len(nz) > 0 else 1e-6
    bordas = np.array([-np.inf, -lim, lim, np.inf])
    p = np.histogram(d_obs, bins=bordas)[0] / len(d_obs)
    q = np.histogram(d_pred, bins=bordas)[0] / len(d_pred)
    q = np.clip(q, eps, 1)
    q /= q.sum()
    return float(-np.sum(p * np.log(q)))


# ── DTW com banda de Sakoe-Chiba ──────────────────────────────────────────────
def _dtw_numpy(a, b, w):
    """DTW vetorizado por antidiagonais (usado quando o numba não está instalado)."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for k in range(2, n + m + 1):
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        dentro = np.abs(i - j) <= w
        i, j = i[dentro], j[dentro]
        if len(i):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + np.minimum(np.minimum(D[i - 1, j], D[i, j - 1]), D[i - 1, j - 1])
    return np.sqrt(D[n, m])


try:
    from numba import njit

    @njit(cache=False)
    def _dtw_nucleo(a, b, w):
        n, m = len(a), len(b)
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(max(1, i - w), min(m, i + w) + 1):
                custo = (a[i - 1] - b[j - 1]) ** 2
                D[i, j] = custo + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
        return np.sqrt(D[n, m])
except ImportError:
    _dtw_nucleo = _dtw_numpy


def dtw(a, b, frac_banda: float = 0.15) -> float:
    """Distância DTW com banda de Sakoe-Chiba de `frac_banda` do comprimento."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(_dtw_nucleo(a, b, max(1, int(max(len(a), len(b)) * frac_banda))))


# ── Validação da imputação ────────────────────────────────────────────────────
METRICAS_RECONSTRUCAO = ['DTW', 'Viés', 'KS', 'DA', 'MDA', 'MAED', 'CETrend']


def metricas_reconstrucao(verdade, pred) -> dict:
    """Métricas de um trecho reconstruído (verdade e valores preenchidos)."""
    ks, ks_p = ks_2samp(verdade, pred)
    return {'DTW': dtw(verdade, pred), 'Viés': float(np.mean(pred - verdade)),
            'KS': float(ks), 'KS_p': float(ks_p), 'DA': da(verdade, pred), 'MDA': mda(verdade, pred),
            'MAED': maed(verdade, pred), 'CETrend': ce_trend(verdade, pred)}


# ── Previsão ──────────────────────────────────────────────────────────────────
METRICAS_PREVISAO = ['MASE', 'RMSSE', 'R²', 'DA', 'MDA', 'MAED', 'CETrend']
MENOR_MELHOR = {'MASE', 'RMSSE', 'MAED', 'CETrend'}


def r2(obs, pred) -> float:
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    return np.nan if ss_tot == 0 else float(1 - np.sum((obs - pred) ** 2) / ss_tot)


def escalas_ingenuo_sazonal(y_treino: pd.Series, m: int = 24) -> tuple[float, float]:
    """Escalas do MASE e do RMSSE: erros do ingênuo sazonal (y_t − y_{t−m}) na grade
    horária, só com pares de horas medidas."""
    d = (y_treino - y_treino.shift(m)).dropna().to_numpy()
    if len(d) == 0:
        return np.nan, np.nan
    return float(np.mean(np.abs(d))), float(np.sqrt(np.mean(d ** 2)))


def metricas_previsao(obs: pd.Series, pred: pd.Series, y_treino_original: pd.Series, m: int = 24) -> dict:
    """Métricas nas horas do teste com medição original e previsão disponível."""
    pred = pred.reindex(obs.index)
    mask = obs.notna() & pred.notna()
    o, p = obs[mask].to_numpy(float), pred[mask].to_numpy(float)
    if len(o) == 0:
        return {k: np.nan for k in METRICAS_PREVISAO} | {'N_obs': 0}
    s_mae, s_rmse = escalas_ingenuo_sazonal(y_treino_original, m)
    return {'MASE': np.mean(np.abs(o - p)) / s_mae, 'RMSSE': np.sqrt(np.mean((o - p) ** 2)) / s_rmse,
            'R²': r2(o, p), 'DA': da(o, p), 'MDA': mda(o, p), 'MAED': maed(o, p),
            'CETrend': ce_trend(o, p), 'N_obs': int(len(o))}
