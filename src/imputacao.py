"""Remoção dos valores reprovados no CQ e imputação hierárquica das falhas.

Hierarquia (pela duração de cada falha contínua):
    ≤ T1        → interpolação linear no tempo
    T1+1 a T2   → média móvel centrada de 24 h
    T2+1 a T3   → STL (tendência + sazonal, período de 24 h)
    > T3        → Prophet (sazonalidades diária, semanal e anual)
Posições que o método principal deixar sem valor são preenchidas pelos seguintes na
ordem da CADEIA.
"""
import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from .config import CATEGORIAS_FALHA, DATA_INICIO, LIMITES, T1, T2, T3

# Persistência do sinal constante: só remove o que fica marcado em ≥ 80% de uma janela de 48 h
PERSIST_JANELA, PERSIST_MIN_OBS, PERSIST_FRAC = '48h', 36, 0.8

# Ordem de reserva (fallback): (coluna, rótulo em 'metodo')
CADEIA = [('INTERP', 'Interpolação'), ('MA', 'Média móvel'), ('STL', 'STL'), ('PROP', 'Prophet')]

# Origem de cada valor da série
ORIGENS = ('observado', 'faltante_original', 'fora_da_faixa', 'sinal_constante')


def silenciar_prophet():
    """Desliga o log do Stan/Prophet (também precisa ser chamado nos processos paralelos)."""
    for nome in ('cmdstanpy', 'prophet'):
        logging.getLogger(nome).disabled = True


# ── Métodos de preenchimento ──────────────────────────────────────────────────
def preencher_interp(df: pd.DataFrame, alvo: str, limite: int = None) -> pd.DataFrame:
    """Interpolação linear no tempo (só dentro da série; no máximo `limite` horas seguidas)."""
    out = df.copy()
    out['INTERP'] = out[alvo].interpolate(method='time', limit_area='inside', limit=limite)
    return out


def preencher_media_movel(df: pd.DataFrame, alvo: str, janela: int = 24) -> pd.DataFrame:
    """Preenche com a média móvel centrada (falhas muito maiores que a janela ficam sem valor)."""
    out = df.copy()
    out['MA'] = out[alvo].fillna(out[alvo].rolling(janela, min_periods=1, center=True).mean())
    return out


def preencher_stl(df: pd.DataFrame, alvo: str, periodo: int = 24) -> pd.DataFrame:
    """Preenche com tendência + sazonal de uma STL robusta.
    A STL é ajustada sobre a série com as falhas interpoladas (só como entrada)."""
    out = df.copy()
    ts = df[alvo].interpolate(limit_direction='both').ffill().bfill()
    stl = STL(ts, period=periodo, robust=True).fit()
    out['STL'] = df[alvo].fillna(stl.trend + stl.seasonal)
    return out


def preencher_prophet(df: pd.DataFrame, alvo: str, cps: float = 0.1, sps: float = 10.0) -> pd.DataFrame:
    """Prophet (sazonalidades diária, semanal e anual) ajustado só nos pontos observados.
    'PROP' guarda a previsão em todos os instantes."""
    from prophet import Prophet

    silenciar_prophet()
    base = df[[alvo]].rename_axis('ds').reset_index().rename(columns={alvo: 'y'})
    modelo = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True,
                     changepoint_prior_scale=cps, seasonality_prior_scale=sps,
                     uncertainty_samples=0)   # só a previsão central é usada
    modelo.fit(base.dropna(subset=['y']))
    previsao = modelo.predict(base[['ds']])
    out = df.copy()
    out['PROP'] = previsao['yhat'].to_numpy()
    return out


def preencher_hierarquico(df: pd.DataFrame, alvo: str, metodos: dict,
                          t1: int = T1, t2: int = T2, t3: int = T3) -> pd.DataFrame:
    """Combina os métodos pela duração da falha.

    `metodos` associa cada coluna da CADEIA a um DataFrame que a contém; um método
    ausente é ignorado. Retorna df com as colunas 'preenchido' e 'metodo'.
    """
    nan = df[alvo].isna()
    id_falha = (~nan).cumsum()
    tamanho = nan.groupby(id_falha).transform('sum').where(nan, 0)
    nivel = np.select([tamanho <= t1, tamanho <= t2, tamanho <= t3], [0, 1, 2], default=3)

    out = df.copy()
    out['preenchido'] = df[alvo]
    out['metodo'] = pd.Series(pd.NA, index=df.index, dtype='object')
    for k, (col, rotulo) in enumerate(CADEIA):
        if col not in metodos:
            continue
        vals = metodos[col][col]
        usar = nan & (nivel <= k) & out['preenchido'].isna() & vals.notna()
        out.loc[usar, 'preenchido'] = vals[usar]
        out.loc[usar, 'metodo'] = rotulo
    return out


# ── Pipeline completo de uma série ────────────────────────────────────────────
def periodo_variavel(df: pd.DataFrame, var: str, inicio: pd.Timestamp = DATA_INICIO) -> pd.DataFrame:
    """Recorta de `inicio` (comum a todas as séries) até a última medição da variável."""
    ini = pd.Timestamp(inicio)
    fim = df[var].last_valid_index()
    if df.index[0] > ini:   # a estação começa depois do início comum: completa com horas sem dado
        df = df.reindex(pd.date_range(ini, df.index[-1], freq='h'))
        for col in df.columns:
            if col.endswith(('_cq1', '_cq2')):
                df[col] = df[col].fillna('sem_dado')
    return df.loc[ini:fim]


def executar_pipeline(df: pd.DataFrame, est: str, var: str, inicio: pd.Timestamp = DATA_INICIO,
                      t1: int = T1, t2: int = T2, t3: int = T3) -> pd.DataFrame:
    """Remove os valores reprovados no CQ e preenche todas as falhas de uma variável.

    Etapas
    ------
    1. Recorta o período comum (início → última medição da variável).
    2. Remove (NaN) os valores reprovados no CQ1 e os marcados como constantes no CQ2
       que persistem em ≥ PERSIST_FRAC de uma janela de PERSIST_JANELA.
    3. Imputação hierárquica da série com CQ; se sobrar NaN, reaplica uma vez.
    4. Limita os valores à faixa física da variável.
    5. Aplica cada método sozinho (INTERP, MA, STL, PROP) à série ORIGINAL, sem a
       remoção do CQ, para os baselines.

    Colunas do resultado
    --------------------
    <var>      : série com CQ (NaN nas posições removidas ou sem medição)
    original   : série original (NaN só onde não havia medição)
    preenchido : série completa (hierarquia sobre a série com CQ)
    metodo     : método usado em cada posição imputada
    imputado   : True onde a hierarquia imputou um valor
    origem     : 'observado' | 'faltante_original' | 'fora_da_faixa' | 'sinal_constante'
    INTERP, MA, STL, PROP : cada método sozinho sobre a série original
    O resumo da execução fica em `.attrs['log']`.
    """
    d = periodo_variavel(df, var, inicio)[[var, f'{var}_cq1', f'{var}_cq2']].copy()

    # Remoção dos valores marcados (só na série da hierarquia)
    faltante = d[var].isna()
    fora_faixa = d[f'{var}_cq1'].isin(['abaixo', 'acima'])
    marcado_cq2 = (d[f'{var}_cq2'] == 'constante').astype(float)
    constante = marcado_cq2.rolling(PERSIST_JANELA, min_periods=PERSIST_MIN_OBS).mean() > PERSIST_FRAC
    constante &= ~faltante & ~fora_faixa

    origem = pd.Series('observado', index=d.index)
    origem[faltante] = 'faltante_original'
    origem[fora_faixa] = 'fora_da_faixa'
    origem[constante] = 'sinal_constante'

    original = d[[var]].copy()
    serie = original.copy()
    serie.loc[fora_faixa | constante, var] = np.nan

    def modelos(base):
        return {'INTERP': preencher_interp(base, var, limite=t1),
                'MA': preencher_media_movel(base, var),
                'STL': preencher_stl(base, var),
                'PROP': preencher_prophet(base, var)}

    def imputar(base):
        metodos = modelos(base)
        return preencher_hierarquico(base, var, metodos, t1, t2, t3), metodos

    res, metodos = imputar(serie)
    resta = res['preenchido'].isna()
    if resta.any():   # reaplica uma vez sobre a série já preenchida
        res2, _ = imputar(res[['preenchido']].rename(columns={'preenchido': var}))
        res.loc[resta, ['preenchido', 'metodo']] = res2.loc[resta, ['preenchido', 'metodo']].to_numpy()

    res['preenchido'] = res['preenchido'].clip(*LIMITES[var])
    res['imputado'] = serie[var].isna()
    res['origem'] = origem

    # Modelos isolados na série original (se o CQ não removeu nada, são os mesmos)
    isolados = metodos if not (fora_faixa | constante).any() else modelos(original)
    for col, _ in CADEIA:
        res[col] = isolados[col][col]
    res['original'] = original[var]

    n, c = len(res), origem.value_counts()
    res.attrs['log'] = (
        f"{est} · {var:23s} {d.index[0].date()} → {d.index[-1].date()}"
        f" | faltante {c.get('faltante_original', 0) / n:5.1%}"
        f", fora da faixa {c.get('fora_da_faixa', 0) / n:5.1%}"
        f", constante {c.get('sinal_constante', 0) / n:5.1%}"
        f" | imputado {res['imputado'].mean():5.1%}, restam {int(res['preenchido'].isna().sum())} NaN")
    return res


# ── Falhas ────────────────────────────────────────────────────────────────────
def categoria_falha(tamanho, t1: int = T1, t2: int = T2, t3: int = T3):
    """Categoria (CATEGORIAS_FALHA) de uma falha ou de um array de durações (h)."""
    return np.array(CATEGORIAS_FALHA, dtype=object)[np.searchsorted([t1, t2, t3], tamanho, side='left')]


def contar_falhas(falha: pd.Series, t1: int = T1, t2: int = T2, t3: int = T3) -> tuple:
    """Número de sequências contínuas de True em `falha` em cada categoria."""
    corridas = (falha != falha.shift()).cumsum()
    if not falha.any():
        return 0, 0, 0, 0
    dur = falha[falha].groupby(corridas[falha]).size()
    return (int((dur <= t1).sum()), int(((dur > t1) & (dur <= t2)).sum()),
            int(((dur > t2) & (dur <= t3)).sum()), int((dur > t3).sum()))


def categoria_por_posicao(falha: pd.Series) -> pd.Series:
    """Para cada posição em falha, a categoria da falha contínua a que ela pertence."""
    corrida = (falha != falha.shift()).cumsum()
    tamanho = falha.groupby(corrida).transform('size')
    cat = pd.Series(pd.NA, index=falha.index, dtype='object')
    cat[falha] = categoria_falha(tamanho[falha].to_numpy())
    return cat
