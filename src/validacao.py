"""Validação da imputação: falhas sintéticas (holdouts aleatórios e validação cruzada temporal).

O método hierárquico preenche a série COM controle de qualidade; os baselines e os
modelos isolados preenchem a série ORIGINAL, sem a remoção do CQ. As mesmas falhas
sintéticas são abertas nas duas séries, e a verdade é sempre um trecho aprovado no CQ.
"""
import numpy as np
import pandas as pd

from .config import CATEGORIAS_FALHA, LIMITES, T1, T2, T3
from .imputacao import (categoria_falha, preencher_hierarquico, preencher_interp,
                        preencher_media_movel, preencher_prophet, preencher_stl)
from .metricas import METRICAS_RECONSTRUCAO, metricas_reconstrucao

# Métodos comparados
METODOS = ['Baseline I', 'Baseline II', 'Baseline III', 'MA isolada', 'STL isolada', 'Hierárquico']
CORES_METODOS = {
    'Baseline I':   '#aaaaaa',
    'Baseline II':  '#f4a261',
    'Baseline III': '#e76f51',
    'MA isolada':   '#e9c46a',
    'STL isolada':  '#2a9d8f',
    'Hierárquico':  '#264653',
}

# Holdouts aleatórios
N_HOLDOUT = 20                   # falhas sintéticas por série
GAP_MIN = max(1, T1 // 2)        # menor falha sorteada (h)
GAP_MAX = T3 * 4                 # maior falha sorteada (h)
BUFFER = max(48, T1 * 4)         # horas observadas exigidas de cada lado da falha
LIMITES_SORTEIO = [0, T1, T2, T3, GAP_MAX + 1]   # um intervalo por categoria

# Validação cruzada temporal (tsCV)
JANELA_INICIAL = 365 * 24        # horas mínimas antes do primeiro fold
PASSO = 91 * 24                  # avanço entre folds (≈ 1 trimestre)
CONTEXTO = 48                    # horas observadas exigidas de cada lado da falha
TAMANHOS_TSCV = dict(zip(CATEGORIAS_FALHA, [T1, T2, T3, 2 * T3]))   # um tamanho por categoria


# ── Preenchimento por todos os métodos ────────────────────────────────────────
def preencher_todos(serie_cq: pd.Series, serie_original: pd.Series, var: str, com_prophet: bool = True,
                    prop_cq: pd.Series = None, prop_original: pd.Series = None,
                    t1: int = T1, t2: int = T2, t3: int = T3) -> dict:
    """Preenche as falhas com cada método (todos limitados à faixa física).

    serie_cq       : série com CQ → só o Hierárquico
    serie_original : série sem CQ → baselines e modelos isolados
    prop_cq / prop_original : previsões do Prophet já ajustadas sem ver os valores
                              retidos (reaproveitadas em vez de reajustar o modelo)
    """
    def modelos(serie, prop):
        base = serie.to_frame(var)
        m = {'INTERP': preencher_interp(base, var, limite=t1),
             'MA': preencher_media_movel(base, var),
             'STL': preencher_stl(base, var)}
        if prop is not None:
            m['PROP'] = prop.reindex(serie.index).rename('PROP').to_frame()
        elif com_prophet:
            m['PROP'] = preencher_prophet(base, var)
        else:   # sem Prophet: a STL ocupa o último nível
            m['PROP'] = m['STL'].rename(columns={'STL': 'PROP'})
        return base, m

    usa_prophet = com_prophet or prop_cq is not None
    base_cq, m_cq = modelos(serie_cq, prop_cq)
    if prop_cq is None and prop_original is None and serie_original.equals(serie_cq):
        m_orig = m_cq                      # o CQ não removeu nada: mesmos modelos
    else:
        _, m_orig = modelos(serie_original, prop_original)
    out = {'Baseline I': serie_original.ffill().bfill(),
           'Baseline II': serie_original.interpolate(method='time').ffill().bfill(),
           'MA isolada': m_orig['MA']['MA'],
           'STL isolada': m_orig['STL']['STL'],
           'Hierárquico': preencher_hierarquico(base_cq, var, m_cq, t1, t2, t3)['preenchido']}
    if usa_prophet:
        out['Baseline III'] = serie_original.fillna(m_orig['PROP']['PROP'])
    vmin, vmax = LIMITES[var]
    return {k: out[k].clip(vmin, vmax) for k in METODOS if k in out}


# ── Verificações ──────────────────────────────────────────────────────────────
def tamanho_falha(serie: pd.Series, ini: int, fim: int) -> int:
    """Duração (h) do bloco contínuo de NaN que contém [ini, fim). É maior que fim − ini
    se a falha encostar em outro NaN (falha real ou valor removido pelo CQ)."""
    nan = serie.isna().to_numpy()
    if not nan[ini:fim].all():
        return -1
    a, b = ini, fim
    while a > 0 and nan[a - 1]:
        a -= 1
    while b < len(nan) and nan[b]:
        b += 1
    return b - a


def conferir_falhas(series: dict, falhas: list, contexto: str):
    """Garante que cada falha sintética (início, tamanho) tem exatamente o tamanho pedido."""
    erros = [(nome, ini, g, tamanho_falha(s, ini, ini + g)) for nome, s in series.items()
             for ini, g in falhas if tamanho_falha(s, ini, ini + g) != g]
    assert not erros, f'{contexto}: falhas com tamanho alterado (série, início, pedido, real): {erros[:5]}'


def avaliar(verdade, pred, **info) -> dict:
    """Métricas só quando o método preenche a falha inteira (cobertura = 100%)."""
    ok = ~np.isnan(pred)
    linha = {**info, 'cobertura': float(ok.mean())}
    if ok.all() and len(verdade) >= 2:
        linha.update(metricas_reconstrucao(verdade, pred))
    return linha


# ── Holdouts aleatórios ───────────────────────────────────────────────────────
def _corrida_adiante(b: np.ndarray) -> np.ndarray:
    """Para cada posição, quantos True seguidos começam nela."""
    idx = np.arange(len(b))
    falsos = np.flatnonzero(~b)
    k = np.searchsorted(falsos, idx)
    proximo_falso = np.where(k < len(falsos), falsos[np.minimum(k, max(len(falsos) - 1, 0))], len(b))
    return np.where(b, proximo_falso - idx, 0)


def sortear_holdouts(serie: pd.Series, n: int, rng) -> list:
    """Sorteia até n falhas (início, tamanho) em trechos observados, sem sobreposição.
    Estratificado: primeiro a categoria (mesma chance) e depois o tamanho dentro dela."""
    livre = serie.notna().to_numpy().copy()
    holdouts = []
    for _ in range(n * 20):
        if len(holdouts) == n:
            break
        k = int(rng.integers(len(CATEGORIAS_FALHA)))
        g = int(rng.integers(max(GAP_MIN, LIMITES_SORTEIO[k] + 1), min(LIMITES_SORTEIO[k + 1], GAP_MAX) + 1))
        inicios = np.flatnonzero(_corrida_adiante(livre) >= g + 2 * BUFFER)
        if len(inicios) == 0:
            continue
        s = int(rng.choice(inicios))
        holdouts.append((s + BUFFER, g))
        livre[s:s + g + 2 * BUFFER] = False
    return holdouts


def validar_holdouts(est: str, var: str, serie_cq: pd.Series, serie_original: pd.Series, semente: int) -> list:
    """Abre N_HOLDOUT falhas ao mesmo tempo e preenche a série inteira uma vez por método."""
    rng = np.random.default_rng(semente)
    holdouts = sortear_holdouts(serie_cq, N_HOLDOUT, rng)   # falha + BUFFER observados na série com CQ
    masc_cq, masc_orig = serie_cq.copy(), serie_original.copy()
    for s, g in holdouts:
        masc_cq.iloc[s:s + g] = np.nan
        masc_orig.iloc[s:s + g] = np.nan
    conferir_falhas({'CQ': masc_cq, 'original': masc_orig}, holdouts, f'holdouts {est} {var}')
    candidatos = preencher_todos(masc_cq, masc_orig, var, com_prophet=True)
    linhas = []
    for s, g in holdouts:
        verdade = serie_cq.iloc[s:s + g].to_numpy(float)
        for metodo, pred in candidatos.items():
            linhas.append(avaliar(verdade, pred.iloc[s:s + g].to_numpy(float),
                                  Estação=est, Variável=var, holdout=s, tamanho=g,
                                  Categoria=categoria_falha(g), Método=metodo))
    return linhas


# ── Validação cruzada temporal ────────────────────────────────────────────────
def folds_tscv(serie: pd.Series, tamanho: int) -> list:
    """(início da falha, fim do fold) de cada fold válido: falha e CONTEXTO horas de cada
    lado totalmente observadas, para que a falha não se junte a uma falha real."""
    n, obs = len(serie), serie.notna().to_numpy()
    folds = []
    for fim in range(JANELA_INICIAL, n - CONTEXTO - max(TAMANHOS_TSCV.values()), PASSO):
        ini = fim - tamanho
        if ini - CONTEXTO >= 0 and obs[ini - CONTEXTO:fim + CONTEXTO].all():
            folds.append((ini, fim))
    return folds


def tscv_serie(est: str, var: str, serie_cq: pd.Series, serie_original: pd.Series,
               categoria: str, tamanho: int) -> list:
    """tsCV de uma série e um tamanho de falha.

    O Prophet é ajustado uma vez por versão da série (CQ / original), com todas as falhas
    desse tamanho mascaradas. Os demais métodos rodam numa janela local em torno de cada falha.
    """
    folds = folds_tscv(serie_cq, tamanho)
    if not folds:
        return []
    masc_cq, masc_orig = serie_cq.copy(), serie_original.copy()
    for ini, fim in folds:
        masc_cq.iloc[ini:fim] = np.nan
        masc_orig.iloc[ini:fim] = np.nan
    conferir_falhas({'CQ': masc_cq, 'original': masc_orig}, [(i, f - i) for i, f in folds],
                    f'tsCV {est} {var} {categoria}')
    prop_cq = preencher_prophet(masc_cq.to_frame(var), var)['PROP']
    prop_orig = prop_cq if masc_orig.equals(masc_cq) else preencher_prophet(masc_orig.to_frame(var), var)['PROP']

    idx, n = serie_cq.index, len(serie_cq)
    linhas = []
    for ini, fim in folds:
        verdade = serie_cq.iloc[ini:fim].to_numpy(float)
        lo, hi = max(0, ini - CONTEXTO * 4), min(n, fim + CONTEXTO)
        jan_cq, jan_orig = serie_cq.iloc[lo:hi].copy(), serie_original.iloc[lo:hi].copy()
        jan_cq.iloc[ini - lo:fim - lo] = np.nan
        jan_orig.iloc[ini - lo:fim - lo] = np.nan
        conferir_falhas({'CQ': jan_cq, 'original': jan_orig}, [(ini - lo, tamanho)],
                        f'tsCV {est} {var} {categoria} {idx[fim]}')
        try:
            candidatos = preencher_todos(jan_cq, jan_orig, var,
                                         prop_cq=prop_cq.iloc[lo:hi], prop_original=prop_orig.iloc[lo:hi])
        except Exception:
            continue
        for metodo in METODOS:
            pred = candidatos[metodo].iloc[ini - lo:fim - lo].to_numpy(float)
            linhas.append(avaliar(verdade, pred, Estação=est, Variável=var, fim_fold=idx[fim],
                                  Categoria=categoria, tamanho=tamanho, Método=metodo))
    return linhas


# ── Resumos ───────────────────────────────────────────────────────────────────
def resumo_metodos(df: pd.DataFrame, metodos: list = METODOS) -> pd.DataFrame:
    """Média ± desvio de cada métrica por método (só falhas totalmente preenchidas)."""
    linhas = []
    for metodo in metodos:
        sub = df[df['Método'] == metodo]
        aval = sub.dropna(subset=['DTW'])
        linha = {'Método': metodo, 'N': len(aval), 'Cobertura (%)': round(100 * sub['cobertura'].mean(), 1)}
        for col in METRICAS_RECONSTRUCAO:
            linha[f'{col} média'] = round(aval[col].mean(), 4)
            linha[f'{col} dp'] = round(aval[col].std(), 4)
        linha['KS p<0,05 (%)'] = round((aval['KS_p'] < 0.05).mean() * 100, 1)
        linhas.append(linha)
    return pd.DataFrame(linhas).set_index('Método')


def tabela_dtw_por_categoria(df: pd.DataFrame, metodos: list = METODOS) -> pd.DataFrame:
    """Texto 'média ± dp (N=...)' do DTW por categoria de falha e método."""
    g = df.dropna(subset=['DTW']).groupby(['Categoria', 'Método'], observed=False)['DTW']
    tab = (g.mean().round(3).astype(str) + ' ± ' + g.std().round(3).astype(str)
           + ' (N=' + g.count().astype(str) + ')').unstack('Método')
    tab = tab.reindex(index=CATEGORIAS_FALHA, columns=[m for m in metodos if m in tab.columns])
    return tab.fillna('—').replace(r'^nan ± nan \(N=0\)$', '—', regex=True)


def melhor_metodo(df: pd.DataFrame, metodos: list = METODOS) -> pd.DataFrame:
    """Método com menor DTW médio por variável e categoria. Só concorrem os métodos
    avaliados em todas as falhas da célula (cobertura completa)."""
    d = df.dropna(subset=['DTW'])
    g = d.groupby(['Variável', 'Categoria', 'Método'], observed=True)['DTW']
    media = g.mean().unstack('Método').reindex(columns=[m for m in metodos if m in d['Método'].unique()])
    n = g.count().unstack('Método').reindex(columns=media.columns).fillna(0)
    media = media.where(n.eq(n.max(axis=1), axis=0))
    return media.idxmin(axis=1).unstack('Categoria').reindex(columns=CATEGORIAS_FALHA)


def vitorias(df: pd.DataFrame, chave: list, ordem_variaveis: list) -> pd.DataFrame:
    """% das falhas em que cada método teve o menor DTW (empates contam para todos)."""
    d = df.dropna(subset=['DTW']).copy()
    d['vence'] = np.isclose(d['DTW'], d.groupby(chave, observed=True)['DTW'].transform('min'),
                            rtol=1e-9, atol=1e-12)
    n_falhas = d.drop_duplicates(chave).groupby(['Variável', 'Categoria'], observed=True).size()
    v = (d[d['vence']].groupby(['Variável', 'Categoria', 'Método'], observed=True).size()
         .unstack('Método').fillna(0).div(n_falhas, axis=0) * 100)
    indice = pd.MultiIndex.from_product([ordem_variaveis, CATEGORIAS_FALHA], names=['Variável', 'Categoria'])
    return v.reindex(columns=[m for m in METODOS if m in v.columns]).reindex(indice).round(1)
