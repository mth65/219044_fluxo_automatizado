#!/usr/bin/env python3
"""Fluxo automatizado de análise do dataset de cimento com nano-aditivos.

O script executa, em sequência e sem intervenção manual:

    1. leitura e validação do arquivo de dados brutos;
    2. estatística descritiva;
    3. resumo por tipo de nano-aditivo e por concentração;
    4. matriz de correlação de Pearson;
    5. ajuste de modelo de regressão linear múltipla (OLS);
    6. geração de figuras e de um relatório em Markdown.

Uso:
    python src/fluxo_analise.py
    python src/fluxo_analise.py --entrada data/dados_brutos.csv --saida outputs

Saídas geradas em ``outputs/``:
    tabelas/descritiva.csv
    tabelas/resumo_por_aditivo.csv
    tabelas/resumo_por_concentracao.csv
    tabelas/correlacao.csv
    tabelas/modelo_ols.csv
    figuras/*.png
    resumo.md
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #

RAIZ = Path(__file__).resolve().parents[1]

# Nome original da coluna -> nome interno usado na análise
MAPA_COLUNAS = {
    "Nano-silica (% BWOC)": "nano_silica",
    "Nano-alumina (% BWOC)": "nano_alumina",
    "Nano-titanium dioxide (% BWOC)": "nano_titania",
    "Density (g/cm3)": "densidade",
    "Temperature (°C)": "temperatura",
    "UCS (Mpa)": "ucs",
}

NANO_ADITIVOS = ["nano_silica", "nano_alumina", "nano_titania"]
ORDEM_ADITIVOS = ["Nano-sílica", "Nano-alumina", "Nano-TiO₂"]
ROTULOS = {
    "nano_silica": "Nano-sílica",
    "nano_alumina": "Nano-alumina",
    "nano_titania": "Nano-TiO₂",
    "densidade": "Densidade",
    "temperatura": "Temperatura",
    "ucs": "UCS",
}
UNIDADES = {
    "nano_silica": "% BWOC",
    "nano_alumina": "% BWOC",
    "nano_titania": "% BWOC",
    "densidade": "g/cm³",
    "temperatura": "°C",
    "ucs": "MPa",
}

# Limites físicos plausíveis usados na validação (não são valores de projeto)
FAIXAS_VALIDAS = {
    "nano_silica": (0.0, 5.0),
    "nano_alumina": (0.0, 5.0),
    "nano_titania": (0.0, 5.0),
    "densidade": (1.0, 2.5),
    "temperatura": (20.0, 200.0),
    "ucs": (0.0, 100.0),
}

log = logging.getLogger("fluxo")


# --------------------------------------------------------------------------- #
# Etapa 1 - leitura e validação
# --------------------------------------------------------------------------- #
def carregar_dados(caminho: Path) -> pd.DataFrame:
    """Lê o CSV bruto, padroniza nomes de colunas e valida o conteúdo."""
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {caminho}")

    bruto = pd.read_csv(caminho)
    bruto.columns = [c.strip() for c in bruto.columns]

    ausentes = [c for c in MAPA_COLUNAS if c not in bruto.columns]
    if ausentes:
        raise ValueError(f"Colunas obrigatórias ausentes no CSV: {ausentes}")

    df = bruto[list(MAPA_COLUNAS)].rename(columns=MAPA_COLUNAS).astype(float)
    log.info("Dados carregados: %d amostras e %d variáveis", *df.shape)

    nulos = int(df.isna().sum().sum())
    if nulos:
        log.warning("%d valores nulos encontrados; linhas incompletas serão removidas", nulos)
        df = df.dropna().reset_index(drop=True)

    for coluna, (minimo, maximo) in FAIXAS_VALIDAS.items():
        fora = df[(df[coluna] < minimo) | (df[coluna] > maximo)]
        if not fora.empty:
            log.warning(
                "%d registros de '%s' fora da faixa esperada [%s, %s]",
                len(fora), coluna, minimo, maximo,
            )

    duplicadas = int(df.duplicated().sum())
    if duplicadas:
        log.info("%d linhas idênticas (réplicas) identificadas", duplicadas)

    return df


def classificar_aditivo(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as colunas 'aditivo' (tipo predominante) e 'concentracao' (% BWOC)."""
    df = df.copy()
    df["total_nano"] = df[NANO_ADITIVOS].sum(axis=1)
    df["concentracao"] = df[NANO_ADITIVOS].max(axis=1)

    condicoes = [df[c] > 0 for c in NANO_ADITIVOS]
    df["aditivo"] = np.select(condicoes, NANO_ADITIVOS, default="sem nano")
    df["aditivo"] = df["aditivo"].map(lambda v: ROTULOS.get(v, v))

    # Classificação de controle de qualidade do resultado mecânico
    df["faixa_ucs"] = pd.cut(
        df["ucs"],
        bins=[0, 25, 30, np.inf],
        labels=["< 25 MPa", "25-30 MPa", "> 30 MPa"],
    )
    return df


# --------------------------------------------------------------------------- #
# Etapas 2 a 4 - estatística descritiva, resumos e correlação
# --------------------------------------------------------------------------- #
def estatistica_descritiva(df: pd.DataFrame) -> pd.DataFrame:
    colunas = NANO_ADITIVOS + ["densidade", "temperatura", "ucs"]
    desc = df[colunas].describe().T
    desc["cv_%"] = (desc["std"] / desc["mean"] * 100).round(2)
    desc["amplitude"] = (desc["max"] - desc["min"]).round(3)
    return desc.round(3).rename(index=ROTULOS)


def resumo_por_aditivo(df: pd.DataFrame) -> pd.DataFrame:
    resumo = (
        df.groupby("aditivo", observed=True)["ucs"]
        .agg(n="count", media="mean", desvio_padrao="std", minimo="min", maximo="max")
        .round(2)
    )
    resumo["ep"] = (resumo["desvio_padrao"] / np.sqrt(resumo["n"])).round(2)
    return resumo.sort_values("media", ascending=False)


def resumo_por_concentracao(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["aditivo", "concentracao"], observed=True)["ucs"]
        .agg(n="count", media="mean", desvio_padrao="std", minimo="min", maximo="max")
        .round(2)
        .reset_index()
        .sort_values(["aditivo", "concentracao"])
    )


def matriz_correlacao(df: pd.DataFrame) -> pd.DataFrame:
    colunas = NANO_ADITIVOS + ["densidade", "temperatura", "ucs"]
    corr = df[colunas].corr(method="pearson")
    corr.index = [ROTULOS[c] for c in corr.index]
    corr.columns = [ROTULOS[c] for c in corr.columns]
    return corr.round(3)


# --------------------------------------------------------------------------- #
# Etapa 5 - modelo de regressão
# --------------------------------------------------------------------------- #
def ajustar_modelo(df: pd.DataFrame) -> tuple[object, pd.DataFrame]:
    """Ajusta UCS em função da densidade, temperatura, aditivo e concentração."""
    dados = df.copy()
    # Somente categorias presentes nos dados entram no modelo (evita matriz
    # de delineamento com posto deficiente quando não há amostra de controle).
    presentes = [n for n in ROTULOS.values() if n in set(dados["aditivo"])]
    dados["aditivo"] = pd.Categorical(
        dados["aditivo"], categories=presentes
    )
    formula = "ucs ~ densidade + temperatura + C(aditivo) + concentracao"
    modelo = smf.ols(formula, data=dados).fit()

    tabela = pd.DataFrame(
        {
            "coeficiente": modelo.params,
            "erro_padrao": modelo.bse,
            "t": modelo.tvalues,
            "p_valor": modelo.pvalues,
        }
    ).round(4)
    tabela["significativo_5%"] = np.where(tabela["p_valor"] < 0.05, "sim", "não")
    return modelo, tabela


# --------------------------------------------------------------------------- #
# Etapa 6 - figuras
# --------------------------------------------------------------------------- #
def configurar_estilo() -> None:
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 9})


def figura_ucs_vs_densidade(df: pd.DataFrame, destino: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(
        data=df, x="densidade", y="ucs", hue="aditivo", style="aditivo",
        s=45, alpha=0.85, ax=ax,
    )
    sns.regplot(
        data=df, x="densidade", y="ucs", scatter=False, color="black",
        line_kws={"ls": "--", "lw": 1.4}, ax=ax,
    )
    ax.set_xlabel("Densidade (g/cm³)")
    ax.set_ylabel("UCS (MPa)")
    ax.set_title("Resistência à compressão vs. densidade da pasta")
    ax.legend(title="Nano-aditivo", fontsize=8, title_fontsize=8)
    fig.savefig(destino)
    plt.close(fig)


def figura_distribuicao(df: pd.DataFrame, destino: Path) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(9.5, 4.2))
    sns.boxplot(
        data=df, x="aditivo", y="ucs", hue="aditivo", legend=False,
        hue_order=ORDEM_ADITIVOS, ax=eixos[0],
    )
    eixos[0].set_xlabel("")
    eixos[0].set_ylabel("UCS (MPa)")
    eixos[0].set_title("Distribuição por tipo de nano-aditivo")
    eixos[0].tick_params(axis="x", rotation=15)

    # Média ± erro padrão por concentração, desenhado manualmente para manter
    # o eixo de concentração numérico.
    resumo = (
        df.groupby(["aditivo", "concentracao"], observed=True)["ucs"]
        .agg(media="mean", desvio="std", n="count")
        .reset_index()
    )
    resumo["ep"] = resumo["desvio"] / np.sqrt(resumo["n"])
    cores = dict(zip(ORDEM_ADITIVOS, sns.color_palette("deep", len(ORDEM_ADITIVOS))))
    for aditivo, grupo in resumo.groupby("aditivo", observed=True):
        grupo = grupo.sort_values("concentracao")
        eixos[1].errorbar(
            grupo["concentracao"], grupo["media"], yerr=grupo["ep"],
            marker="o", capsize=3, lw=1.5, label=aditivo, color=cores.get(aditivo),
        )
    eixos[1].set_xlabel("Concentração (% BWOC)")
    eixos[1].set_ylabel("UCS média (MPa)")
    eixos[1].set_title("Efeito da concentração (± erro padrão)")
    eixos[1].legend(title="", fontsize=7)
    fig.savefig(destino)
    plt.close(fig)


def figura_correlacao(df: pd.DataFrame, destino: Path) -> None:
    corr = matriz_correlacao(df)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Correlação de Pearson entre as variáveis")
    fig.savefig(destino)
    plt.close(fig)


def figura_temperatura(df: pd.DataFrame, destino: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(data=df, x="temperatura", y="ucs", hue="aditivo", s=40, alpha=0.8, ax=ax)
    sns.regplot(
        data=df, x="temperatura", y="ucs", scatter=False, color="black",
        line_kws={"ls": "--", "lw": 1.4}, ax=ax,
    )
    ax.set_xlabel("Temperatura (°C)")
    ax.set_ylabel("UCS (MPa)")
    ax.set_title("Resistência à compressão vs. temperatura de cura")
    ax.legend(title="Nano-aditivo", fontsize=8, title_fontsize=8)
    fig.savefig(destino)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #
def escrever_relatorio(
    df: pd.DataFrame,
    por_aditivo: pd.DataFrame,
    por_concentracao: pd.DataFrame,
    corr: pd.DataFrame,
    modelo,
    coef: pd.DataFrame,
    destino: Path,
) -> None:
    melhor = por_aditivo.index[0]
    pior = por_aditivo.index[-1]
    linha_ucs = corr.loc["UCS"]
    correlacoes = (
        linha_ucs.drop("UCS").sort_values(key=np.abs, ascending=False)
    )

    linhas = [
        "# Resumo automático da análise",
        "",
        "Relatório gerado por `src/fluxo_analise.py`.",
        "",
        "## Visão geral",
        "",
        f"- Amostras analisadas: **{len(df)}**",
        f"- Tipos de nano-aditivo: **{df['aditivo'].nunique()}**",
        f"- Concentrações avaliadas: **{', '.join(f'{c:.1f}' for c in sorted(df['concentracao'].unique()))} % BWOC**",
        f"- Faixa de densidade: **{df['densidade'].min():.2f} – {df['densidade'].max():.2f} g/cm³**",
        f"- Faixa de temperatura: **{df['temperatura'].min():.1f} – {df['temperatura'].max():.1f} °C**",
        f"- UCS média: **{df['ucs'].mean():.2f} ± {df['ucs'].std():.2f} MPa**",
        "",
        "## Desempenho por nano-aditivo",
        "",
        f"- Maior UCS média: **{melhor}** ({por_aditivo.loc[melhor, 'media']:.2f} MPa)",
        f"- Menor UCS média: **{pior}** ({por_aditivo.loc[pior, 'media']:.2f} MPa)",
        "",
        "## Variáveis mais associadas à UCS (correlação de Pearson)",
        "",
    ]
    for nome, valor in correlacoes.items():
        linhas.append(f"- {nome}: **{valor:+.2f}**")

    linhas += [
        "",
        "## Modelo de regressão linear múltipla",
        "",
        "`UCS ~ densidade + temperatura + C(aditivo) + concentracao`",
        "",
        f"- R² = **{modelo.rsquared:.3f}** | R² ajustado = **{modelo.rsquared_adj:.3f}**",
        f"- RMSE = **{np.sqrt(modelo.mse_resid):.2f} MPa**",
        f"- F = **{modelo.fvalue:.2f}** (p = {modelo.f_pvalue:.2e})",
        "",
        "| Termo | Coeficiente | p-valor |",
        "| --- | ---: | ---: |",
    ]
    for termo, linha in coef.iterrows():
        linhas.append(f"| `{termo}` | {linha['coeficiente']:+.3f} | {linha['p_valor']:.4f} |")

    linhas += [
        "",
        "## Arquivos gerados",
        "",
        "- `tabelas/descritiva.csv`",
        "- `tabelas/resumo_por_aditivo.csv`",
        "- `tabelas/resumo_por_concentracao.csv`",
        "- `tabelas/correlacao.csv`",
        "- `tabelas/modelo_ols.csv`",
        "- `figuras/01_ucs_vs_densidade.png`",
        "- `figuras/02_distribuicao_ucs.png`",
        "- `figuras/03_correlacao.png`",
        "- `figuras/04_ucs_vs_temperatura.png`",
        "",
        "> Relatório descritivo e exploratório. A interpretação física dos resultados",
        "> deve considerar o plano experimental e as condições de laboratório.",
        "",
    ]
    destino.write_text("\n".join(linhas), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Orquestração
# --------------------------------------------------------------------------- #
def executar(entrada: Path, saida: Path) -> None:
    configurar_estilo()
    dir_tabelas = saida / "tabelas"
    dir_figuras = saida / "figuras"
    dir_tabelas.mkdir(parents=True, exist_ok=True)
    dir_figuras.mkdir(parents=True, exist_ok=True)

    log.info("Etapa 1/6 - leitura e validação")
    df = classificar_aditivo(carregar_dados(entrada))

    log.info("Etapa 2/6 - estatística descritiva")
    desc = estatistica_descritiva(df)
    por_aditivo = resumo_por_aditivo(df)
    por_concentracao = resumo_por_concentracao(df)
    desc.to_csv(dir_tabelas / "descritiva.csv")
    por_aditivo.to_csv(dir_tabelas / "resumo_por_aditivo.csv")
    por_concentracao.to_csv(dir_tabelas / "resumo_por_concentracao.csv", index=False)

    log.info("Etapa 3/6 - matriz de correlação")
    corr = matriz_correlacao(df)
    corr.to_csv(dir_tabelas / "correlacao.csv")

    log.info("Etapa 4/6 - modelo de regressão")
    modelo, coef = ajustar_modelo(df)
    coef.to_csv(dir_tabelas / "modelo_ols.csv")

    log.info("Etapa 5/6 - figuras")
    figura_ucs_vs_densidade(df, dir_figuras / "01_ucs_vs_densidade.png")
    figura_distribuicao(df, dir_figuras / "02_distribuicao_ucs.png")
    figura_correlacao(df, dir_figuras / "03_correlacao.png")
    figura_temperatura(df, dir_figuras / "04_ucs_vs_temperatura.png")

    log.info("Etapa 6/6 - relatório")
    escrever_relatorio(
        df, por_aditivo, por_concentracao, corr, modelo, coef, saida / "resumo.md"
    )

    log.info("Fluxo concluído. Saídas em: %s", saida)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--entrada", type=Path, default=RAIZ / "data" / "dados_brutos.csv")
    parser.add_argument("--saida", type=Path, default=RAIZ / "outputs")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        executar(args.entrada, args.saida)
    except (FileNotFoundError, ValueError) as erro:
        log.error("%s", erro)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
