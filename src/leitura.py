"""Leitura dos CSVs horários da CETESB."""
import re
from pathlib import Path

import pandas as pd

from .config import DADOS_BRUTOS, DATA_INICIO, ORDEM, VARIAVEIS

PADRAO_ARQUIVO = re.compile(r'^(?P<estacao>EF\d+)\s*-\s*(?P<var>.+)\.csv$', re.IGNORECASE)


def ler_csv_cetesb(caminho: Path, inicio: pd.Timestamp = DATA_INICIO) -> pd.Series:
    """Lê um CSV da CETESB (2 linhas de cabeçalho, ';' e vírgula decimal) e devolve a
    coluna 'Media' (média horária) a partir de `inicio`."""
    df = pd.read_csv(caminho, sep=';', skiprows=2, decimal=',', encoding='latin1', usecols=['Data', 'Media'])
    df['Data'] = pd.to_datetime(df['Data'], format='%d/%m/%Y %H:%M')
    df = df[df['Data'] >= inicio]
    s = df.set_index('Data')['Media'].astype(float)
    return s[~s.index.duplicated(keep='first')]


def carregar_estacoes(pasta: Path = DADOS_BRUTOS, inicio: pd.Timestamp = DATA_INICIO) -> dict:
    """Lê todos os arquivos '<estação> - <variável>.csv' da pasta.

    Retorna {estação: DataFrame horário contínuo com uma coluna por variável (em ORDEM)}.
    """
    series = {}
    for caminho in sorted(Path(pasta).glob('*.csv')):
        m = PADRAO_ARQUIVO.match(caminho.name)
        if m and m['var'].strip().lower() in VARIAVEIS:
            var = VARIAVEIS[m['var'].strip().lower()][0]
            series.setdefault(m['estacao'].upper(), {})[var] = ler_csv_cetesb(caminho, inicio)
    if not series:
        raise FileNotFoundError(f'Nenhum CSV da CETESB encontrado em {pasta}')
    return {est: pd.DataFrame(v).reindex(columns=ORDEM).asfreq('h') for est, v in sorted(series.items())}


def salvar_csv(df: pd.DataFrame, caminho: Path, **kwargs):
    """Salva no mesmo formato dos arquivos da CETESB (';' e vírgula decimal)."""
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, sep=';', decimal=',', **kwargs)


def ler_csv(caminho: Path, **kwargs) -> pd.DataFrame:
    """Lê um CSV salvo por `salvar_csv`."""
    return pd.read_csv(caminho, sep=';', decimal=',', **kwargs)
