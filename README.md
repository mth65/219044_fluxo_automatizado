# 219044 — Fluxo automatizado de análise de dados

Repositório do fluxo automatizado de tratamento e análise do conjunto de dados
experimentais de **resistência à compressão (UCS)** de pastas de cimento
aditivadas com nanopartículas.

O objetivo é transformar a planilha bruta de laboratório em resultados
reprodutíveis com **um único comando**: validação dos dados, estatística
descritiva, comparação entre aditivos, análise de correlação, modelo de
regressão e relatório final.

---

## Estrutura do repositório

```
219044_fluxo_automatizado/
├── data/
│   └── dados_brutos.csv        # planilha original, sem alterações
├── src/
│   └── fluxo_analise.py        # fluxo completo de análise
├── outputs/                    # gerado automaticamente
│   ├── tabelas/                # resultados em CSV
│   ├── figuras/                # gráficos em PNG
│   └── resumo.md               # relatório automático
├── requirements.txt
└── README.md
```

O arquivo em `data/` é mantido exatamente como recebido do laboratório. Toda
padronização de nomes de colunas, validação e cálculo é feita pelo script, de
modo que a origem dos dados permanece rastreável.

---

## Conjunto de dados

`data/dados_brutos.csv` — 195 registros e 6 variáveis.

| Coluna original | Variável | Unidade | Faixa observada |
| --- | --- | --- | --- |
| `Nano-silica (% BWOC)` | Teor de nano-sílica | % BWOC | 0,00 – 0,30 |
| `Nano-alumina (% BWOC)` | Teor de nano-alumina | % BWOC | 0,00 – 0,30 |
| `Nano-titanium dioxide (% BWOC)` | Teor de nano-TiO₂ | % BWOC | 0,00 – 0,30 |
| `Density (g/cm3)` | Densidade da pasta | g/cm³ | 1,87 – 1,97 |
| `Temperature (°C)` | Temperatura de cura | °C | 60,0 – 93,3 |
| `UCS (Mpa)` | Resistência à compressão | MPa | 20,09 – 38,13 |

O delineamento é do tipo *one-factor-at-a-time*: cada corpo de prova recebe
**um único** nano-aditivo, em três concentrações (0,1 / 0,2 / 0,3 % BWOC),
com cerca de 20 a 25 réplicas por condição (9 condições no total). Não há
amostra de referência sem nano-aditivo na planilha, portanto todas as
comparações são feitas **entre** os três aditivos.

---

## Como executar

```bash
# 1. ambiente virtual (recomendado)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. dependências
pip install -r requirements.txt

# 3. executar o fluxo
python src/fluxo_analise.py
```

Opções de linha de comando:

```bash
python src/fluxo_analise.py --entrada data/dados_brutos.csv --saida outputs
```

O script é idempotente: cada execução sobrescreve `outputs/` com os resultados
calculados a partir dos dados atuais.

---

## Etapas do fluxo

1. **Leitura e validação** — verifica a presença das colunas obrigatórias,
   converte tipos, remove registros incompletos e sinaliza valores fora de
   faixas físicas plausíveis.
2. **Classificação experimental** — identifica o nano-aditivo de cada corpo de
   prova e sua concentração (% BWOC).
3. **Estatística descritiva** — média, desvio-padrão, coeficiente de variação
   e amplitude para todas as variáveis.
4. **Comparação entre aditivos** — UCS média, desvio-padrão e erro padrão por
   tipo de aditivo e por concentração.
5. **Correlação de Pearson** — matriz completa e mapa de calor.
6. **Regressão linear múltipla (OLS)** — modelo
   `UCS ~ densidade + temperatura + aditivo + concentração`, com coeficientes,
   erro padrão, estatística *t* e p-valor.
7. **Relatório** — `outputs/resumo.md` consolidado automaticamente.

---

## Principais resultados

**Resumo por nano-aditivo (UCS, MPa)**

| Nano-aditivo | n | Média | Desvio-padrão | Mín. | Máx. |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano-sílica | 69 | 29,83 | 3,72 | 22,23 | 38,13 |
| Nano-alumina | 65 | 28,53 | 3,39 | 20,09 | 36,82 |
| Nano-TiO₂ | 61 | 27,36 | 3,27 | 21,04 | 33,93 |

**Correlação com a UCS**

| Variável | r de Pearson |
| --- | ---: |
| Densidade | **+0,70** |
| Temperatura | **+0,43** |
| Nano-TiO₂ | −0,28 |
| Nano-sílica | +0,18 |
| Nano-alumina | +0,02 |

A densidade da pasta é a variável mais associada ao ganho de resistência,
seguida pela temperatura de cura. Entre os aditivos, a nano-sílica apresenta a
maior média e a nano-TiO₂ a menor; o efeito da concentração é negativo no
modelo conjunto (−5,0 MPa por 1 % BWOC adicional), indicando que, na faixa
estudada, o aumento do teor não traz ganho de resistência.

**Modelo ajustado**

| Métrica | Valor |
| --- | ---: |
| R² | 0,771 |
| R² ajustado | 0,765 |
| RMSE | 1,75 MPa |
| F (p-valor) | 127,5 (1,4 × 10⁻⁵⁸) |

Cerca de 77 % da variabilidade da UCS é explicada por densidade, temperatura,
tipo de aditivo e concentração — os quatro termos são significativos a 5 %.

---

## Figuras geradas

| Arquivo | Conteúdo |
| --- | --- |
| `outputs/figuras/01_ucs_vs_densidade.png` | UCS em função da densidade, por aditivo |
| `outputs/figuras/02_distribuicao_ucs.png` | Distribuição por aditivo e efeito da concentração |
| `outputs/figuras/03_correlacao.png` | Mapa de calor da correlação de Pearson |
| `outputs/figuras/04_ucs_vs_temperatura.png` | UCS em função da temperatura de cura |

![UCS vs. densidade](outputs/figuras/01_ucs_vs_densidade.png)

![Distribuição e efeito da concentração](outputs/figuras/02_distribuicao_ucs.png)

---

## Reprodutibilidade

- Dados brutos preservados em `data/`, sem edição manual.
- Resultados numéricos sempre derivados do script, nunca digitados à mão.
- Saídas em formatos abertos (CSV e PNG), fáceis de versionar e comparar.
- Dependências fixadas em `requirements.txt`.

## Limitações

- O conjunto não inclui amostra de controle sem nano-aditivo, o que impede
  quantificar o ganho absoluto em relação à pasta de referência.
- Delineamento *one-factor-at-a-time* não permite avaliar interações entre os
  três nano-aditivos.
- Os resultados são descritivos e exploratórios; a interpretação física deve
  considerar as condições de laboratório e o plano experimental original.
