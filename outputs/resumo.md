# Resumo automático da análise

Relatório gerado por `src/fluxo_analise.py`.

## Visão geral

- Amostras analisadas: **195**
- Tipos de nano-aditivo: **3**
- Concentrações avaliadas: **0.1, 0.2, 0.3 % BWOC**
- Faixa de densidade: **1.87 – 1.97 g/cm³**
- Faixa de temperatura: **60.0 – 93.3 °C**
- UCS média: **28.62 ± 3.60 MPa**

## Desempenho por nano-aditivo

- Maior UCS média: **Nano-sílica** (29.83 MPa)
- Menor UCS média: **Nano-TiO₂** (27.36 MPa)

## Variáveis mais associadas à UCS (correlação de Pearson)

- Densidade: **+0.70**
- Temperatura: **+0.43**
- Nano-TiO₂: **-0.28**
- Nano-sílica: **+0.18**
- Nano-alumina: **+0.02**

## Modelo de regressão linear múltipla

`UCS ~ densidade + temperatura + C(aditivo) + concentracao`

- R² = **0.771** | R² ajustado = **0.765**
- RMSE = **1.75 MPa**
- F = **127.48** (p = 1.36e-58)

| Termo | Coeficiente | p-valor |
| --- | ---: | ---: |
| `Intercept` | -105.928 | 0.0000 |
| `C(aditivo)[T.Nano-alumina]` | -1.429 | 0.0000 |
| `C(aditivo)[T.Nano-TiO₂]` | -2.477 | 0.0000 |
| `densidade` | +65.577 | 0.0000 |
| `temperatura` | +0.145 | 0.0000 |
| `concentracao` | -5.001 | 0.0015 |

## Arquivos gerados

- `tabelas/descritiva.csv`
- `tabelas/resumo_por_aditivo.csv`
- `tabelas/resumo_por_concentracao.csv`
- `tabelas/correlacao.csv`
- `tabelas/modelo_ols.csv`
- `figuras/01_ucs_vs_densidade.png`
- `figuras/02_distribuicao_ucs.png`
- `figuras/03_correlacao.png`
- `figuras/04_ucs_vs_temperatura.png`

> Relatório descritivo e exploratório. A interpretação física dos resultados
> deve considerar o plano experimental e as condições de laboratório.
