"""Configurações comuns a todos os notebooks: caminhos, período, variáveis e limiares."""
from pathlib import Path

import pandas as pd

# ── Caminhos ──────────────────────────────────────────────────────────────────
RAIZ = Path(__file__).resolve().parents[1]
DADOS_BRUTOS = RAIZ / 'dados' / 'brutos'             # CSVs da CETESB (QUALAR)
RESULTADOS = RAIZ / 'resultados'
DIR_CQ = RESULTADOS / 'controle_qualidade'
DIR_IMPUTACAO = RESULTADOS / 'imputacao'
DIR_VALIDACAO = RESULTADOS / 'validacao_imputacao'
DIR_PREVISAO = RESULTADOS / 'previsao'

# ── Período ───────────────────────────────────────────────────────────────────
DATA_INICIO = pd.Timestamp('2016-10-01')   # início comum de todas as séries

# ── Variáveis ─────────────────────────────────────────────────────────────────
# sigla no nome do arquivo -> (nome da variável, unidade, mínimo físico, máximo físico)
VARIAVEIS = {
    'od':            ('Oxigênio dissolvido',    'mg/L',  0.0,  14.0),
    'condutividade': ('Condutividade elétrica', 'µS/cm', 10.0, 1000.0),
    'ph':            ('pH',                     '',      4.0,  10.5),
    'temperatura':   ('Temperatura da água',    '°C',    8.0,  38.0),
    'turbidez':      ('Turbidez',               'NTU',   0.0,  1000.0),
}
ORDEM = [v[0] for v in VARIAVEIS.values()]                 # ordem das tabelas e figuras
UNIDADE = {v[0]: v[1] for v in VARIAVEIS.values()}
LIMITES = {v[0]: (v[2], v[3]) for v in VARIAVEIS.values()}
SIGLA = {v[0]: k for k, v in VARIAVEIS.items()}           # nome da variável -> sigla do arquivo

# ── Limiares da imputação hierárquica (duração da falha, em horas) ────────────
T1 = 10   # ≤ T1          → interpolação linear
T2 = 42   # T1 + 1 a T2   → média móvel centrada de 24 h
T3 = 72   # T2 + 1 a T3   → STL; acima de T3 → Prophet

CATEGORIAS_FALHA = [f'Curta (≤{T1} h)', f'Média I ({T1 + 1}–{T2} h)',
                    f'Média II ({T2 + 1}–{T3} h)', f'Longa (>{T3} h)']

SEMENTE = 42


def rotulo_eixo(var: str) -> str:
    """Nome da variável com a unidade entre parênteses, quando houver."""
    return f'{var} ({UNIDADE[var]})' if UNIDADE[var] else var
