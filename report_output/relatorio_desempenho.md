# Avaliação comparativa de modelos de aprendizagem de máquina

> **Relatório técnico para uso em artigo científico**  
> Gerado automaticamente em 2026-11-27 14:28 UTC

## Resumo

Este estudo compara quatro modelos de regressão para a predição da resistência à compressão não confinada (UCS): Regressão Linear, KNN, Random Forest e Extra Trees. A avaliação foi realizada em 5 repetições com sementes distintas, mantendo a fração de teste em 25%. O **Random Forest** obteve o maior Índice Composto de Desempenho (ICD) médio, de **67,72 pontos**, combinando R², RMSE e MAPE com pesos iguais. O teste de Friedman para o ICD resultou em p = **0,516**.

**Palavras-chave:** aprendizagem de máquina; regressão; UCS; cimento; validação repetida; comparação estatística.

## 1. Introdução

Modelos de aprendizagem de máquina podem apoiar a estimativa da resistência mecânica de pastas de cimento submetidas a diferentes condições de formulação e cura. Este relatório apresenta uma comparação reprodutível entre modelos lineares, baseados em vizinhança e baseados em árvores, com foco em desempenho preditivo e estabilidade entre divisões treino-teste.

## 2. Materiais e métodos

O conjunto analisado contém **195 observações**, **5 variáveis preditoras** e o alvo `UCS (Mpa)`. As variáveis incluem os teores de nano-sílica, nano-alumina e nano-dióxido de titânio, densidade e temperatura. Em cada repetição, o arquivo JSON registra a divisão realizada pelo `read_data.py`, com 75% das observações para treinamento e 25% para teste.

### 2.1 Modelos avaliados

| Modelo | Descrição |
| --- | --- |
| Regressão Linear | Relação linear entre preditores e UCS. |
| KNN | Cinco vizinhos mais próximos, com padronização das variáveis e ponderação pela distância. |
| Random Forest | 300 árvores, com agregação de árvores de decisão e aleatoriedade controlada pela semente. |
| Extra Trees | 300 árvores extremamente aleatorizadas, como família complementar ao Random Forest. |

### 2.2 Métricas

Foram utilizadas três métricas: R² (maior é melhor), RMSE em MPa (menor é melhor) e MAPE em percentual (menor é melhor). As previsões, valores observados e resíduos estão preservados no JSON de entrada.

### 2.3 Índice Composto de Desempenho

Para facilitar uma decisão multicritério, foi criado o **ICD**, definido em escala de 0 a 100. Para cada semente, cada métrica foi normalizada entre os quatro modelos: R² pela regra de benefício (maior valor recebe maior pontuação) e RMSE/MAPE pela regra de custo (menor valor recebe maior pontuação). O ICD é a média aritmética dos três escores, com pesos iguais. Assim, o índice é apropriado para ordenar os modelos dentro deste experimento, mas não deve ser interpretado como uma métrica absoluta transferível para outro conjunto de dados.

### 2.4 Testes estatísticos

Como cada modelo foi avaliado nas mesmas cinco sementes, foram usados testes pareados. O teste de Friedman foi aplicado globalmente para cada métrica. Quando comparações par a par são consideradas, o teste de Wilcoxon signed-rank foi utilizado e os p-valores foram ajustados pelo método de Holm-Bonferroni. O nível de significância adotado foi α = 0,05.

## 3. Resultados

### 3.1 Desempenho médio

| Modelo | R² (média ± DP) | RMSE (MPa) | MAPE (%) | ICD (0–100) | Vitórias no ICD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0,714 ± 0,046 | 1,837 ± 0,103 | 5,261 ± 0,343 | **67,72** ± 33,41 | 1/5 |
| Regressão Linear | 0,703 ± 0,077 | 1,861 ± 0,168 | 5,350 ± 0,542 | **62,06** ± 41,25 | 2/5 |
| KNN | 0,707 ± 0,068 | 1,850 ± 0,177 | 5,401 ± 0,491 | **58,57** ± 43,22 | 1/5 |
| Extra Trees | 0,681 ± 0,049 | 1,941 ± 0,117 | 5,538 ± 0,354 | **31,49** ± 45,67 | 1/5 |

![Distribuição das métricas](figuras/01_distribuicao_metricas.png)

*Figura 1 — Distribuição das métricas de desempenho nas cinco sementes. Os pontos representam repetições individuais.*

![Índice composto](figuras/02_indice_composto.png)

*Figura 2 — Distribuição do Índice Composto de Desempenho (ICD).*

### 3.2 Teste global de Friedman

| Métrica | Estatística de Friedman | p-valor | Decisão (α = 0,05) |
| --- | ---: | ---: | --- |
| R² | 2,040 | 0,564 | Sem diferença significativa |
| RMSE (MPa) | 2,040 | 0,564 | Sem diferença significativa |
| MAPE (%) | 2,520 | 0,472 | Sem diferença significativa |
| ICD | 2,280 | 0,516 | Sem diferença significativa |

O teste de Friedman avalia se há evidência de que pelo menos um modelo apresenta desempenho diferente dos demais considerando as cinco sementes como blocos pareados. Com apenas cinco repetições, os resultados devem ser interpretados como evidência exploratória e não como confirmação definitiva de superioridade.

### 3.3 Comparações pareadas

A tabela abaixo apresenta os resultados das comparações de Wilcoxon com correção de Holm. Para reduzir o tamanho do corpo principal, são mostradas as comparações do ICD; todas as métricas individuais estão disponíveis em `tabelas/testes_wilcoxon.csv`.

| Métrica | Modelo A | Modelo B | Diferença mediana A − B | p ajustado (Holm) | Significativo |
| --- | --- | --- | ---: | ---: | --- |
| ICD | Regressão Linear | KNN | 3,35 | 1,000 | não |
| ICD | Regressão Linear | Random Forest | 4,70 | 1,000 | não |
| ICD | Regressão Linear | Extra Trees | 61,29 | 1,000 | não |
| ICD | KNN | Random Forest | -16,34 | 1,000 | não |
| ICD | KNN | Extra Trees | 29,24 | 1,000 | não |
| ICD | Random Forest | Extra Trees | 59,18 | 1,000 | não |

![Médias e variabilidade](figuras/03_medias_e_variabilidade.png)

*Figura 3 — Médias e desvios-padrão das métricas e do ICD.*

![Heatmap das médias](figuras/04_heatmap_medias.png)

*Figura 4 — Mapa de calor dos valores médios.*

## 4. Discussão

Considerando o ICD, o **Random Forest** ocupou a primeira posição média (67,72 pontos). O ranking deve ser lido em conjunto com as métricas originais: um índice composto pode ocultar trocas entre R² e medidas de erro. A variabilidade entre sementes também é relevante: modelos com média próxima, mas desvio-padrão menor, tendem a apresentar comportamento mais estável sob diferentes divisões dos dados.

O resultado não constitui uma validação externa. As cinco repetições usam divisões aleatórias do mesmo conjunto, e não substituem validação cruzada aninhada, validação temporal ou avaliação em amostras provenientes de outro experimento. Além disso, o MAPE pode ser sensível a alvos próximos de zero; neste conjunto, os valores de UCS são positivos, mas a métrica deve ser reavaliada caso o domínio dos dados mude.

## 5. Conclusão

O pipeline produziu uma comparação reproduzível entre quatro modelos, preservando métricas por semente, previsões, resíduos, parâmetros e testes estatísticos. Dentro do desenho experimental adotado, o **Random Forest** apresentou o melhor desempenho agregado pelo ICD. Recomenda-se confirmar essa ordenação com validação cruzada repetida e conjunto externo antes de utilizar o modelo em decisões de projeto ou publicação como evidência confirmatória.

## 6. Reprodutibilidade e arquivos suplementares

O relatório foi gerado exclusivamente a partir de `resultados_modelos.json`. O script executável é `report_performance.py`; as tabelas numéricas estão no diretório `tabelas/` e as figuras em `figuras/`.

- Versão Python registrada na entrada: `3.12.3`
- scikit-learn registrado na entrada: `1.9.1`
- Sementes analisadas: `42, 123, 2024, 7, 99`
- Data de geração do JSON de entrada: `2026-11-27T14:14:07.670421+00:00`

### Referência do conjunto de dados

https://www.sciencedirect.com/science/article/pii/S1875510021000238

---
*Relatório gerado automaticamente para análise técnica. Valores numéricos foram arredondados apenas na apresentação; os CSVs preservam a precisão calculada.*
