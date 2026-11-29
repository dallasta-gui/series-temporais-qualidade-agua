"""Controle de qualidade (CQ) das séries horárias.

CQ1 — limites físicos: marca valores fora de [mínimo, máximo] de cada variável.
CQ2 — sinal artificialmente constante: marca trechos muito menos variáveis do que
      a variável costuma ser na estação (sensor travado, incrustado ou entupido).

Nenhum valor medido é alterado: as marcações ficam nas colunas '<variável>_cq1' e
'<variável>_cq2'.
"""
import numpy as np
import pandas as pd

from .config import LIMITES, ORDEM

# Rótulos das marcações
CQ1_ROTULOS = ('ok', 'abaixo', 'acima', 'sem_dado')
CQ2_ROTULOS = ('ok', 'constante', 'janela_insuficiente', 'nao_avaliado', 'sem_dado')

# Parâmetros padrão do CQ2 (ajustáveis por variável no notebook)
PARAMETROS_CQ2 = dict(janela='48h', frac=0.1, min_obs=24)


def aplicar_cq1(df: pd.DataFrame, limites: dict = LIMITES) -> pd.DataFrame:
    """Acrescenta '<variável>_cq1' ('ok', 'abaixo', 'acima' ou 'sem_dado') para cada variável.
    Os limites são inclusivos."""
    saida = df.copy()
    for var in ORDEM:
        vmin, vmax = limites[var]
        saida[f'{var}_cq1'] = np.select(
            [df[var].isna(), df[var] < vmin, df[var] > vmax],
            ['sem_dado', 'abaixo', 'acima'],
            default='ok',
        )
    return saida


def detectar_constante(
    s: pd.Series,
    janela: str = '48h',
    frac: float = 0.1,
    eps: float | None = None,
    std_max: float | None = None,
    inclinacao_max: float | None = None,
    min_obs: int = 24,
    log: bool = False,
    piso_log: float = 0.1,
) -> pd.Series:
    """Marca os instantes em que o sinal parece artificialmente constante.

    Uma janela móvel (que termina em cada instante) é marcada quando valem, ao mesmo tempo:
      - amplitude (máx − mín)         < eps
      - desvio padrão                 < std_max
      - |inclinação linear| (por hora) < inclinacao_max
    ou quando a janela é exatamente plana (amplitude = 0).

    Por padrão os limiares são relativos: cada um vale `frac` vezes a mediana da mesma
    estatística em todas as janelas da própria série. "Constante" significa, portanto,
    "muito menos variável do que essa variável costuma ser nessa estação". Informar
    `eps`, `std_max` ou `inclinacao_max` fixa o limiar correspondente em unidades absolutas.

    Parâmetros
    ----------
    s              : série horária com DatetimeIndex
    janela         : duração da janela móvel (ex.: '48h')
    frac           : fração da variabilidade típica usada nos limiares relativos
    eps            : amplitude máxima admitida (absoluta; None = relativa)
    std_max        : desvio padrão máximo admitido (absoluto; None = relativo)
    inclinacao_max : |inclinação| máxima admitida por hora (absoluta; None = relativa)
    min_obs        : mínimo de observações válidas na janela
    log            : avalia log10(s) (para variáveis assimétricas, como a turbidez)
    piso_log       : valores abaixo deste são elevados a ele antes do log

    Retorna
    -------
    pd.Series[bool], True onde o sinal é suspeito de ser constante.
    `.attrs['limiares']` guarda os limiares usados (na escala avaliada).
    """
    s = s.dropna()
    if log:
        s = np.log10(s.clip(lower=piso_log))

    r = s.rolling(janela, min_periods=min_obs)
    amp = r.max() - r.min()
    std = r.std()
    # inclinação por hora = cov(t, s) / var(t), com t em horas reais (as lacunas contam)
    t = pd.Series((s.index - s.index[0]) / pd.Timedelta('1h'), index=s.index)
    incl = (r.cov(t) / t.rolling(janela, min_periods=min_obs).var()).abs()

    limiares = {
        'eps': eps if eps is not None else frac * amp.median(),
        'std_max': std_max if std_max is not None else frac * std.median(),
        'inclinacao_max': inclinacao_max if inclinacao_max is not None else frac * incl.median(),
    }
    constante = (((amp < limiares['eps']) & (std < limiares['std_max']) & (incl < limiares['inclinacao_max']))
                 | (amp == 0))
    constante.attrs['limiares'] = limiares
    return constante


def aplicar_cq2(df: pd.DataFrame, parametros: dict) -> tuple[pd.DataFrame, dict]:
    """Acrescenta '<variável>_cq2', avaliando só os valores aprovados no CQ1.

    parametros: {variável: kwargs de `detectar_constante`}.
    Retorna (DataFrame com as marcações, {variável: limiares usados}).
    """
    saida, limiares = df.copy(), {}
    for var in ORDEM:
        p = parametros[var]
        cq1 = df[f'{var}_cq1']
        valido = df[var].where(cq1 == 'ok')
        resultado = detectar_constante(valido, **p)
        limiares[var] = resultado.attrs['limiares']
        constante = resultado.reindex(df.index, fill_value=False)
        n_janela = valido.dropna().rolling(p['janela']).count().reindex(df.index, fill_value=0)
        saida[f'{var}_cq2'] = np.select(
            [cq1 == 'sem_dado', cq1.isin(['abaixo', 'acima']), constante, n_janela < p['min_obs']],
            ['sem_dado', 'nao_avaliado', 'constante', 'janela_insuficiente'],
            default='ok',
        )
    return saida, limiares
