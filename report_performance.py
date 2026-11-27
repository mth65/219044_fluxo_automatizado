# -*- coding: utf-8 -*-
"""Gera relatório profissional de desempenho dos modelos a partir de JSON.

Entrada: resultados_modelos.json, produzido por run_models.py.
Saídas: relatório Markdown, tabelas CSV e figuras PNG em report_output/.

O Índice Composto de Desempenho (ICD) é relativo a cada semente: R² é
normalizado como "maior é melhor"; RMSE e MAPE como "menor é melhor". Os três
escores recebem pesos iguais e são agregados numa escala de 0 a 100.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "resultados_modelos.json"
DEFAULT_OUTPUT = ROOT / "report_output"
METRICS = ["r2", "rmse", "mape"]
METRIC_LABELS = {"r2": "R²", "rmse": "RMSE (MPa)", "mape": "MAPE (%)"}
HIGHER_IS_BETTER = {"r2": True, "rmse": False, "mape": False}
MODEL_LABELS = {
    "regressao_linear": "Regressão Linear",
    "knn": "KNN",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
}
COLORS = {
    "Regressão Linear": "#35608D",
    "KNN": "#D17A22",
    "Random Forest": "#3A8F6B",
    "Extra Trees": "#8B5FA8",
}


def load_results(path: Path) -> tuple[dict, pd.DataFrame]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for run in payload["runs"]:
        for model_key, result in run["models"].items():
            row = {"seed": int(run["seed"]), "model_key": model_key}
            row["model"] = MODEL_LABELS.get(model_key, model_key)
            row.update({metric: float(result["metrics"][metric]) for metric in METRICS})
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("O JSON não contém runs/models com métricas.")
    return payload, frame


def minmax_score(values: pd.Series, higher_is_better: bool) -> pd.Series:
    low, high = values.min(), values.max()
    if np.isclose(high, low):
        return pd.Series(100.0, index=values.index)
    if higher_is_better:
        return (values - low) / (high - low) * 100
    return (high - values) / (high - low) * 100


def add_composite_index(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for metric in METRICS:
        result[f"score_{metric}"] = result.groupby("seed", group_keys=False)[metric].transform(
            lambda values: minmax_score(values, HIGHER_IS_BETTER[metric])
        )
    score_cols = [f"score_{metric}" for metric in METRICS]
    result["icd"] = result[score_cols].mean(axis=1)
    result["icd_rank_seed"] = result.groupby("seed")["icd"].rank(ascending=False, method="min").astype(int)
    return result


def summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("model", sort=False)
    rows = []
    for model, group in grouped:
        row = {"Modelo": model, "n": len(group)}
        for metric in METRICS + ["icd"]:
            row[f"{metric}_media"] = group[metric].mean()
            row[f"{metric}_desvio"] = group[metric].std(ddof=1)
            row[f"{metric}_mediana"] = group[metric].median()
            row[f"{metric}_min"] = group[metric].min()
            row[f"{metric}_max"] = group[metric].max()
        row["vitórias_icd"] = int((group["icd_rank_seed"] == 1).sum())
        rows.append(row)
    result = pd.DataFrame(rows)
    return result.sort_values("icd_media", ascending=False).reset_index(drop=True)


def friedman_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    models = list(frame["model"].drop_duplicates())
    for metric in METRICS + ["icd"]:
        wide = frame.pivot(index="seed", columns="model", values=metric).loc[:, models]
        statistic, pvalue = friedmanchisquare(*[wide[model].values for model in models])
        rows.append({
            "Métrica": METRIC_LABELS.get(metric, "ICD"),
            "estatística_Friedman": statistic,
            "p_valor": pvalue,
            "significativo_5%": "sim" if pvalue < 0.05 else "não",
            "n_blocos": len(wide),
        })
    return pd.DataFrame(rows)


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Correção de Holm-Bonferroni sem dependência de statsmodels."""
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, original_index in enumerate(order):
        value = min(1.0, (len(pvalues) - rank) * pvalues[original_index])
        running = max(running, value)
        adjusted[original_index] = running
    return adjusted.tolist()


def pairwise_table(frame: pd.DataFrame) -> pd.DataFrame:
    models = list(frame["model"].drop_duplicates())
    rows = []
    for metric in METRICS + ["icd"]:
        wide = frame.pivot(index="seed", columns="model", values=metric).loc[:, models]
        pending = []
        for i, model_a in enumerate(models):
            for model_b in models[i + 1 :]:
                a, b = wide[model_a], wide[model_b]
                try:
                    statistic, pvalue = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                except ValueError:
                    statistic, pvalue = np.nan, 1.0
                pending.append({
                    "Métrica": METRIC_LABELS.get(metric, "ICD"),
                    "Modelo A": model_a,
                    "Modelo B": model_b,
                    "mediana_A": a.median(),
                    "mediana_B": b.median(),
                    "diferença_mediana_A_menos_B": (a - b).median(),
                    "estatística_Wilcoxon": statistic,
                    "p_valor": pvalue,
                })
        corrected = holm_adjust([row["p_valor"] for row in pending])
        for row, corrected_p in zip(pending, corrected):
            row["p_ajustado_Holm"] = corrected_p
            row["significativo_5%"] = "sim" if corrected_p < 0.05 else "não"
            rows.append(row)
    return pd.DataFrame(rows)


def format_p(value: float) -> str:
    if value < 0.001:
        return "< 0,001"
    return f"{value:.3f}".replace(".", ",")


def format_num(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def save_figures(frame: pd.DataFrame, output: Path) -> list[str]:
    figures = output / "figuras"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    order = list(frame["model"].drop_duplicates())
    palette = [COLORS.get(name, "#666666") for name in order]

    # Figura 1: distribuição das três métricas.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, metric in zip(axes, METRICS):
        sns.boxplot(data=frame, x="model", y=metric, order=order, palette=palette, hue="model", legend=False, ax=ax)
        sns.stripplot(data=frame, x="model", y=metric, order=order, color="#222222", size=4, alpha=0.7, ax=ax)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("")
        ax.set_ylabel("Valor")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Distribuição das métricas nas cinco sementes", y=1.03, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures / "01_distribuicao_metricas.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figura 2: índice composto.
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=frame, x="model", y="icd", order=order, palette=palette, hue="model", legend=False, ax=ax)
    sns.stripplot(data=frame, x="model", y="icd", order=order, color="#222222", size=5, ax=ax)
    ax.set_title("Índice Composto de Desempenho (ICD)")
    ax.set_xlabel("")
    ax.set_ylabel("ICD (0–100; maior é melhor)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figures / "02_indice_composto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figura 3: médias com barras de desvio padrão.
    summary = frame.groupby("model", sort=False)[METRICS + ["icd"]].agg(["mean", "std"])
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    for ax, metric in zip(axes, METRICS + ["icd"]):
        means = summary[metric]["mean"].reindex(order)
        stds = summary[metric]["std"].reindex(order)
        ax.bar(range(len(order)), means, yerr=stds, color=palette, capsize=4, alpha=0.9)
        ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
        ax.set_title(METRIC_LABELS.get(metric, "ICD"))
        ax.set_ylabel("Média ± DP")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Desempenho médio e variabilidade entre sementes", y=1.03, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures / "03_medias_e_variabilidade.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figura 4: mapa de calor das médias e teste global.
    heat = frame.groupby("model", sort=False)[METRICS + ["icd"]].mean().reindex(order)
    heat = heat.rename(columns={"r2": "R²", "rmse": "RMSE", "mape": "MAPE", "icd": "ICD"})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.5, ax=ax, cbar_kws={"label": "Valor médio"})
    ax.set_title("Médias das métricas por modelo")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figures / "04_heatmap_medias.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [str(Path("figuras") / name) for name in [
        "01_distribuicao_metricas.png", "02_indice_composto.png",
        "03_medias_e_variabilidade.png", "04_heatmap_medias.png",
    ]]


def markdown_report(payload: dict, frame: pd.DataFrame, summary: pd.DataFrame, friedman: pd.DataFrame, pairwise: pd.DataFrame, figure_paths: list[str]) -> str:
    meta, data = payload["metadata"], payload["dataset"]
    best = summary.iloc[0]
    best_model = best["Modelo"]
    best_icd = best["icd_media"]
    global_icd = friedman[friedman["Métrica"] == "ICD"].iloc[0]

    lines = [
        "# Avaliação comparativa de modelos de aprendizagem de máquina",
        "",
        "> **Relatório técnico para uso em artigo científico**  ",
        f"> Gerado automaticamente em {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Resumo",
        "",
        f"Este estudo compara quatro modelos de regressão para a predição da resistência à compressão não confinada (UCS): Regressão Linear, KNN, Random Forest e Extra Trees. A avaliação foi realizada em {meta['n_repeticoes']} repetições com sementes distintas, mantendo a fração de teste em {data['test_size']:.0%}. O **{best_model}** obteve o maior Índice Composto de Desempenho (ICD) médio, de **{format_num(best_icd, 2)} pontos**, combinando R², RMSE e MAPE com pesos iguais. O teste de Friedman para o ICD resultou em p = **{format_p(global_icd['p_valor'])}**.",
        "",
        "**Palavras-chave:** aprendizagem de máquina; regressão; UCS; cimento; validação repetida; comparação estatística.",
        "",
        "## 1. Introdução",
        "",
        "Modelos de aprendizagem de máquina podem apoiar a estimativa da resistência mecânica de pastas de cimento submetidas a diferentes condições de formulação e cura. Este relatório apresenta uma comparação reprodutível entre modelos lineares, baseados em vizinhança e baseados em árvores, com foco em desempenho preditivo e estabilidade entre divisões treino-teste.",
        "",
        "## 2. Materiais e métodos",
        "",
        f"O conjunto analisado contém **{data['total_samples']} observações**, **{data['n_features']} variáveis preditoras** e o alvo `{data['target_names'][0]}`. As variáveis incluem os teores de nano-sílica, nano-alumina e nano-dióxido de titânio, densidade e temperatura. Em cada repetição, o arquivo JSON registra a divisão realizada pelo `read_data.py`, com 75% das observações para treinamento e 25% para teste.",
        "",
        "### 2.1 Modelos avaliados",
        "",
        "| Modelo | Descrição |\n| --- | --- |\n| Regressão Linear | Relação linear entre preditores e UCS. |\n| KNN | Cinco vizinhos mais próximos, com padronização das variáveis e ponderação pela distância. |\n| Random Forest | 300 árvores, com agregação de árvores de decisão e aleatoriedade controlada pela semente. |\n| Extra Trees | 300 árvores extremamente aleatorizadas, como família complementar ao Random Forest. |",
        "",
        "### 2.2 Métricas",
        "",
        "Foram utilizadas três métricas: R² (maior é melhor), RMSE em MPa (menor é melhor) e MAPE em percentual (menor é melhor). As previsões, valores observados e resíduos estão preservados no JSON de entrada.",
        "",
        "### 2.3 Índice Composto de Desempenho",
        "",
        "Para facilitar uma decisão multicritério, foi criado o **ICD**, definido em escala de 0 a 100. Para cada semente, cada métrica foi normalizada entre os quatro modelos: R² pela regra de benefício (maior valor recebe maior pontuação) e RMSE/MAPE pela regra de custo (menor valor recebe maior pontuação). O ICD é a média aritmética dos três escores, com pesos iguais. Assim, o índice é apropriado para ordenar os modelos dentro deste experimento, mas não deve ser interpretado como uma métrica absoluta transferível para outro conjunto de dados.",
        "",
        "### 2.4 Testes estatísticos",
        "",
        "Como cada modelo foi avaliado nas mesmas cinco sementes, foram usados testes pareados. O teste de Friedman foi aplicado globalmente para cada métrica. Quando comparações par a par são consideradas, o teste de Wilcoxon signed-rank foi utilizado e os p-valores foram ajustados pelo método de Holm-Bonferroni. O nível de significância adotado foi α = 0,05.",
        "",
        "## 3. Resultados",
        "",
        "### 3.1 Desempenho médio",
        "",
        "| Modelo | R² (média ± DP) | RMSE (MPa) | MAPE (%) | ICD (0–100) | Vitórias no ICD |\n| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['Modelo']} | {format_num(row['r2_media'])} ± {format_num(row['r2_desvio'])} | {format_num(row['rmse_media'])} ± {format_num(row['rmse_desvio'])} | {format_num(row['mape_media'])} ± {format_num(row['mape_desvio'])} | **{format_num(row['icd_media'], 2)}** ± {format_num(row['icd_desvio'], 2)} | {int(row['vitórias_icd'])}/{int(row['n'])} |"
        )
    lines += [
        "",
        "![Distribuição das métricas](figuras/01_distribuicao_metricas.png)",
        "",
        "*Figura 1 — Distribuição das métricas de desempenho nas cinco sementes. Os pontos representam repetições individuais.*",
        "",
        "![Índice composto](figuras/02_indice_composto.png)",
        "",
        "*Figura 2 — Distribuição do Índice Composto de Desempenho (ICD).*",
        "",
        "### 3.2 Teste global de Friedman",
        "",
        "| Métrica | Estatística de Friedman | p-valor | Decisão (α = 0,05) |\n| --- | ---: | ---: | --- |",
    ]
    for _, row in friedman.iterrows():
        decision = "Diferença significativa" if row["p_valor"] < 0.05 else "Sem diferença significativa"
        lines.append(f"| {row['Métrica']} | {format_num(row['estatística_Friedman'])} | {format_p(row['p_valor'])} | {decision} |")
    lines += [
        "",
        "O teste de Friedman avalia se há evidência de que pelo menos um modelo apresenta desempenho diferente dos demais considerando as cinco sementes como blocos pareados. Com apenas cinco repetições, os resultados devem ser interpretados como evidência exploratória e não como confirmação definitiva de superioridade.",
        "",
        "### 3.3 Comparações pareadas",
        "",
        "A tabela abaixo apresenta os resultados das comparações de Wilcoxon com correção de Holm. Para reduzir o tamanho do corpo principal, são mostradas as comparações do ICD; todas as métricas individuais estão disponíveis em `tabelas/testes_wilcoxon.csv`.",
        "",
        "| Métrica | Modelo A | Modelo B | Diferença mediana A − B | p ajustado (Holm) | Significativo |\n| --- | --- | --- | ---: | ---: | --- |",
    ]
    for _, row in pairwise[pairwise["Métrica"] == "ICD"].iterrows():
        lines.append(f"| ICD | {row['Modelo A']} | {row['Modelo B']} | {format_num(row['diferença_mediana_A_menos_B'], 2)} | {format_p(row['p_ajustado_Holm'])} | {row['significativo_5%']} |")
    lines += [
        "",
        "![Médias e variabilidade](figuras/03_medias_e_variabilidade.png)",
        "",
        "*Figura 3 — Médias e desvios-padrão das métricas e do ICD.*",
        "",
        "![Heatmap das médias](figuras/04_heatmap_medias.png)",
        "",
        "*Figura 4 — Mapa de calor dos valores médios.*",
        "",
        "## 4. Discussão",
        "",
        f"Considerando o ICD, o **{best_model}** ocupou a primeira posição média ({format_num(best_icd, 2)} pontos). O ranking deve ser lido em conjunto com as métricas originais: um índice composto pode ocultar trocas entre R² e medidas de erro. A variabilidade entre sementes também é relevante: modelos com média próxima, mas desvio-padrão menor, tendem a apresentar comportamento mais estável sob diferentes divisões dos dados.",
        "",
        "O resultado não constitui uma validação externa. As cinco repetições usam divisões aleatórias do mesmo conjunto, e não substituem validação cruzada aninhada, validação temporal ou avaliação em amostras provenientes de outro experimento. Além disso, o MAPE pode ser sensível a alvos próximos de zero; neste conjunto, os valores de UCS são positivos, mas a métrica deve ser reavaliada caso o domínio dos dados mude.",
        "",
        "## 5. Conclusão",
        "",
        f"O pipeline produziu uma comparação reproduzível entre quatro modelos, preservando métricas por semente, previsões, resíduos, parâmetros e testes estatísticos. Dentro do desenho experimental adotado, o **{best_model}** apresentou o melhor desempenho agregado pelo ICD. Recomenda-se confirmar essa ordenação com validação cruzada repetida e conjunto externo antes de utilizar o modelo em decisões de projeto ou publicação como evidência confirmatória.",
        "",
        "## 6. Reprodutibilidade e arquivos suplementares",
        "",
        "O relatório foi gerado exclusivamente a partir de `resultados_modelos.json`. O script executável é `report_performance.py`; as tabelas numéricas estão no diretório `tabelas/` e as figuras em `figuras/`.",
        "",
        f"- Versão Python registrada na entrada: `{meta['python']}`",
        f"- scikit-learn registrado na entrada: `{meta['scikit_learn']}`",
        f"- Sementes analisadas: `{', '.join(map(str, meta['seeds']))}`",
        f"- Data de geração do JSON de entrada: `{meta['gerado_em_utc']}`",
        "",
        "### Referência do conjunto de dados",
        "",
        f"{data['reference']}",
        "",
        "---",
        "*Relatório gerado automaticamente para análise técnica. Valores numéricos foram arredondados apenas na apresentação; os CSVs preservam a precisão calculada.*",
        "",
    ]
    return "\n".join(lines)


def execute(input_path: Path, output_dir: Path) -> Path:
    payload, frame = load_results(input_path)
    frame = add_composite_index(frame)
    summary = summary_table(frame)
    friedman = friedman_table(frame)
    pairwise = pairwise_table(frame)
    figures = save_figures(frame, output_dir)

    tables = output_dir / "tabelas"
    tables.mkdir(parents=True, exist_ok=True)
    frame.to_csv(tables / "metricas_por_seed.csv", index=False)
    summary.to_csv(tables / "resumo_comparativo.csv", index=False)
    friedman.to_csv(tables / "teste_friedman.csv", index=False)
    pairwise.to_csv(tables / "testes_wilcoxon.csv", index=False)
    output_dir.joinpath("relatorio_desempenho.md").write_text(
        markdown_report(payload, frame, summary, friedman, pairwise, figures), encoding="utf-8"
    )
    return output_dir / "relatorio_desempenho.md"


def main() -> int:
    parser = argparse.ArgumentParser(description="Gera relatório científico a partir de resultados_modelos.json")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = execute(args.input, args.output)
    print(f"Relatório gerado: {report}")
    print(f"Diretório de saída: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
