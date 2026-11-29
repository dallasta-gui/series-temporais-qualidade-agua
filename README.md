# Controle de qualidade, imputação e previsão de séries de qualidade da água

Fluxo completo de tratamento de séries horárias de monitoramento automático da qualidade da água da CETESB: controle de qualidade, imputação hierárquica das falhas, validação da imputação com falhas sintéticas e avaliação do efeito da imputação na previsão.

**Dados.** Seis estações de monitoramento automático (EF01, EF02, EF03, EF06, EF07 e EF08), com cinco variáveis cada: oxigênio dissolvido (OD), condutividade elétrica, pH, temperatura da água e turbidez. É usada a média horária (coluna `Media`) de 01/10/2016 a outubro de 2026. Fonte: CETESB, sistema QUALAR.

## Estrutura do repositório

```
├── dados/
│   └── brutos/                        CSVs horários da CETESB (<estação> - <variável>.csv)
├── notebooks/
│   ├── 01_controle_qualidade.ipynb    CQ1 (limites físicos) e CQ2 (sinal constante)
│   ├── 02_imputacao.ipynb             remoção dos valores marcados e imputação hierárquica
│   ├── 03_validacao_imputacao.ipynb   holdouts aleatórios e validação cruzada temporal
│   └── 04_previsao.ipynb              previsão com DeepAR, XGBoost, Prophet e SARIMA
├── src/                               código compartilhado pelos notebooks
│   ├── config.py                      caminhos, período, variáveis, limites e limiares
│   ├── leitura.py                     leitura e gravação dos CSVs
│   ├── controle_qualidade.py          CQ1 e CQ2
│   ├── imputacao.py                   métodos de preenchimento e pipeline hierárquico
│   ├── metricas.py                    métricas de reconstrução e de previsão
│   └── validacao.py                   falhas sintéticas, holdouts e tsCV
├── resultados/                        gerado pelos notebooks (tabelas e figuras)
└── requirements.txt
```

## Metodologia

### 1. Controle de qualidade (`01_controle_qualidade.ipynb`)

Nenhum valor é alterado nesta etapa; cada valor recebe uma marcação.

- **CQ1: limites físicos.** Valores fora da faixa plausível são marcados como `abaixo` ou `acima` (limites inclusivos):

  | Variável | Mínimo | Máximo |
  |---|---:|---:|
  | Oxigênio dissolvido (mg/L) | 0 | 14 |
  | Condutividade elétrica (µS/cm) | 10 | 1.000 |
  | pH | 4 | 10,5 |
  | Temperatura da água (°C) | 8 | 38 |
  | Turbidez (NTU) | 0 | 1.000 |

- **CQ2: sinal artificialmente constante.** Em uma janela móvel de 48 h, um instante é marcado quando amplitude, desvio padrão e |inclinação| ficam abaixo de 10% da mediana dessas estatísticas na própria série (limiares relativos a cada estação e variável; a turbidez é avaliada em log10). Janelas exatamente planas são sempre marcadas.

### 2. Imputação hierárquica (`02_imputacao.ipynb`)

Os valores reprovados no CQ1 e os trechos constantes persistentes (≥ 80% de uma janela de 48 h) são removidos, e cada falha é preenchida conforme a sua duração:

| Duração da falha | Método |
|---|---|
| ≤ 10 h | interpolação linear |
| 11 a 42 h | média móvel centrada de 24 h |
| 43 a 72 h | STL (tendência + sazonal, período de 24 h) |
| > 72 h | Prophet (sazonalidades diária, semanal e anual) |

Se um método deixar valores sem preencher, os seguintes da cadeia assumem. O resultado é comparado com cinco referências aplicadas à série original, sem CQ: **Baseline I** (ffill/bfill), **Baseline II** (interpolação linear), **Baseline III** (Prophet), **MA isolada** e **STL isolada**.

### 3. Validação da imputação (`03_validacao_imputacao.ipynb`)

Falhas sintéticas são abertas em trechos medidos e reconstruídas por todos os métodos:

- **Holdouts aleatórios:** 20 falhas por série, de 5 a 288 h, sorteadas de forma estratificada pelas 4 categorias de duração;
- **Validação cruzada temporal:** folds trimestrais, com uma falha de cada categoria (10, 42, 72 e 144 h) ao fim de cada fold.

Métricas: DTW, viés, estatística KS, DA, MDA, MAED e CETrend.

### 4. Previsão (`04_previsao.ipynb`)

DeepAR e XGBoost (AutoGluon-TimeSeries), Prophet e SARIMA são treinados em cada uma das cinco versões preenchidas (treino até 30/06/2026) e preveem julho a setembro de 2026. A verdade é a série **original**. Métricas: MASE e RMSSE (escalados pelo ingênuo sazonal da série original de treino), R², DA, MDA, MAED e CETrend. O Hierárquico é comparado com cada referência por testes t pareado e de Wilcoxon.

## Como executar

Requer Python 3.10 ou superior.

```bash
git clone https://github.com/dallasta-gui/series-temporais-qualidade-agua.git
cd series-temporais-qualidade-agua
pip install -r requirements.txt
jupyter notebook notebooks/
```

Execute os notebooks em ordem (01 → 04): cada um lê os arquivos gerados pelo anterior em `resultados/`. Os notebooks localizam a raiz do repositório sozinhos e podem ser abertos de dentro de `notebooks/` ou da raiz.

No Google Colab, clone o repositório e mude para a pasta dele antes de abrir os notebooks:

```python
!git clone https://github.com/dallasta-gui/series-temporais-qualidade-agua.git
%cd series-temporais-qualidade-agua
!pip install -q prophet autogluon.timeseries
```

**Tempo de execução (aproximado).** O notebook 01 leva poucos minutos. Os notebooks 02 e 03 ajustam o Prophet dezenas a centenas de vezes e levam de dezenas de minutos a algumas horas, conforme o número de núcleos (`N_JOBS`; cada ajuste usa cerca de 1 GB de RAM). O notebook 04 treina 50 modelos no AutoGluon com até 30 min cada; os modelos já treinados são recarregados se a execução for interrompida.

## Resultados gerados

| Pasta | Conteúdo |
|---|---|
| `resultados/controle_qualidade/` | resumos do CQ1 e do CQ2, limiares, valores marcados e figuras por estação |
| `resultados/imputacao/` | séries preenchidas por estação (hierárquico e referências), horas imputadas, resumos e figuras |
| `resultados/validacao_imputacao/` | resumos por método e categoria de falha, vitórias e figuras |
| `resultados/previsao/` | métricas, testes pareados, previsões e figuras |

Os CSVs usam `;` como separador e vírgula decimal, como os arquivos da CETESB. Arquivos grandes (séries completas, `.pkl` e modelos treinados) estão no `.gitignore` e são regenerados pelos notebooks.

## Limitações

- As séries preenchidas são geradas sobre o período completo, então STL, Prophet e a hierarquia usam informação do período de teste ao preencher falhas do treino (vazamento indireto). Os valores imputados nunca são usados como verdade, e o efeito atinge todos os conjuntos, exceto o Baseline I.
- O SARIMA é ajustado só nos últimos 60 dias do treino, por custo computacional.
- Os testes por variável têm n = 6 estações e, portanto, pouco poder estatístico.

## Declaração de uso de IA generativa

Foi utilizada uma ferramenta de inteligência artificial generativa (Claude Code, da Anthropic, com o modelo Claude Opus 5.5) como apoio na organização e refatoração do código, na padronização dos nomes e textos em português e na redação desta documentação.

Todas as decisões técnicas e científicas são dos autores: escolha dos dados, critérios e limiares do controle de qualidade, desenho da imputação hierárquica, estratégia de validação, modelos de previsão, métricas, testes estatísticos e interpretação dos resultados. Os autores revisaram o conteúdo produzido com apoio da ferramenta e são integralmente responsáveis por ele.
