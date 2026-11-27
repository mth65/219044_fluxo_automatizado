# -*- coding: utf-8 -*-
"""Executa e compara modelos de ML para previsão de UCS.

O carregamento dos dados é feito por ``read_data.py``. Para cada uma das cinco
sementes, o conjunto é dividido em treino/teste e os quatro modelos são
ajustados e avaliados no mesmo teste:

1. Regressão Linear;
2. KNN (com padronização das variáveis);
3. Random Forest;
4. Extra Trees (segunda floresta aleatorizada).

Uso:
    python run_models.py
    python run_models.py --data data/dados_brutos.csv --output resultados_modelos.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from read_data import read_data


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "dados_brutos.csv"
DEFAULT_OUTPUT = ROOT / "resultados_modelos.json"
SEEDS = [42, 123, 2024, 7, 99]


def json_number(value: float) -> float | None:
    """Converte números numpy para JSON e evita NaN/Infinity inválidos."""
    value = float(value)
    return value if np.isfinite(value) else None


def metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Calcula as métricas solicitadas no mesmo conjunto de teste."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {
        "r2": json_number(r2_score(y_true, y_pred)),
        "rmse": json_number(rmse),
        "mape": json_number(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "mape_unidade": "percentual",
    }


def modelos(seed: int) -> dict[str, object]:
    """Retorna os quatro estimadores com parâmetros registrados."""
    return {
        "regressao_linear": LinearRegression(),
        "knn": Pipeline(
            [
                ("padronizacao", StandardScaler()),
                ("modelo", KNeighborsRegressor(n_neighbors=5, weights="distance")),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def parametros_modelo(modelo: object) -> dict:
    """Extrai parâmetros serializáveis do estimador."""
    def serializar(valor):
        if isinstance(valor, np.generic):
            return valor.item()
        if isinstance(valor, (str, int, float, bool)) or valor is None:
            return valor
        if isinstance(valor, (list, tuple)):
            return [serializar(item) for item in valor]
        if isinstance(valor, dict):
            return {str(k): serializar(v) for k, v in valor.items()}
        if hasattr(valor, "get_params"):
            return {
                "estimator_class": valor.__class__.__name__,
                "parameters": {
                    str(k): serializar(v)
                    for k, v in valor.get_params(deep=False).items()
                    if not hasattr(v, "fit")
                },
            }
        return repr(valor)

    if hasattr(modelo, "get_params"):
        return {str(k): serializar(v) for k, v in modelo.get_params(deep=False).items()}
    return {"estimator_class": modelo.__class__.__name__}


def executar(data_path: Path, output_path: Path, seeds: list[int]) -> dict:
    resultados: dict = {
        "metadata": {
            "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "script": "run_models.py",
            "loader": "read_data.py",
            "data_path": str(data_path),
            "target": "UCS (Mpa)",
            "metricas": {
                "r2": "coeficiente de determinação; maior é melhor",
                "rmse": "raiz do erro quadrático médio em MPa; menor é melhor",
                "mape": "erro percentual absoluto médio; menor é melhor",
            },
            "mape_unidade": "percentual (não fração)",
            "seeds": seeds,
            "n_repeticoes": len(seeds),
            "n_modelos": 4,
            "observacao_modelos": (
                "A quarta família é Extra Trees, uma floresta aleatorizada complementar "
                "ao Random Forest, pois o pedido listou três nomes para quatro modelos."
            ),
        },
        "dataset": {},
        "runs": [],
        "resumo_por_modelo": {},
    }

    # A leitura e a separação treino/teste são delegadas ao read_data.py.
    # O CSV deste repositório chama-se dados_brutos.csv.
    dataset0 = read_data(str(data_path), test_size=0.25, random_state=seeds[0])
    resultados["dataset"] = {
        "name": dataset0["name"],
        "task": dataset0["task"],
        "feature_names": [str(x) for x in dataset0["feature_names"]],
        "target_names": [str(x) for x in dataset0["target_names"]],
        "total_samples": int(len(dataset0["X_train"]) + len(dataset0["X_test"])),
        "n_features": int(dataset0["n_features"]),
        "test_size": 0.25,
        "reference": dataset0["reference"],
    }

    for seed in seeds:
        dataset = read_data(str(data_path), test_size=0.25, random_state=seed)
        X_train = np.asarray(dataset["X_train"], dtype=float)
        y_train = np.asarray(dataset["y_train"], dtype=float).ravel()
        X_test = np.asarray(dataset["X_test"], dtype=float)
        y_test = np.asarray(dataset["y_test"], dtype=float).ravel()

        run = {
            "seed": seed,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "models": {},
        }

        for nome, modelo in modelos(seed).items():
            modelo.fit(X_train, y_train)
            y_pred = np.asarray(modelo.predict(X_test), dtype=float)
            erros = y_test - y_pred
            run["models"][nome] = {
                "parameters": parametros_modelo(modelo),
                "metrics": metricas(y_test, y_pred),
                "predictions": [json_number(x) for x in y_pred],
                "actual": [json_number(x) for x in y_test],
                "residuals_actual_minus_predicted": [json_number(x) for x in erros],
                "absolute_errors": [json_number(abs(x)) for x in erros],
                "feature_importances": (
                    [json_number(x) for x in modelo.feature_importances_]
                    if hasattr(modelo, "feature_importances_")
                    else None
                ),
                "coefficients": (
                    [json_number(x) for x in modelo.coef_]
                    if hasattr(modelo, "coef_")
                    else None
                ),
                "intercept": (
                    json_number(modelo.intercept_)
                    if hasattr(modelo, "intercept_") and np.ndim(modelo.intercept_) == 0
                    else None
                ),
            }
        resultados["runs"].append(run)

    # Agrega métricas das cinco repetições, preservando também todos os valores.
    for nome in resultados["runs"][0]["models"]:
        metricas_runs = [run["models"][nome]["metrics"] for run in resultados["runs"]]
        agregado = {}
        for metrica in ("r2", "rmse", "mape"):
            valores = np.array([m[metrica] for m in metricas_runs], dtype=float)
            agregado[metrica] = {
                "values_by_seed": {
                    str(seed): json_number(valor)
                    for seed, valor in zip(seeds, valores)
                },
                "mean": json_number(np.mean(valores)),
                "std": json_number(np.std(valores, ddof=1)),
                "min": json_number(np.min(valores)),
                "max": json_number(np.max(valores)),
                "median": json_number(np.median(valores)),
            }
        resultados["resumo_por_modelo"][nome] = agregado

    # Ranking por média: R2 desc; RMSE e MAPE asc.
    nomes = list(resultados["resumo_por_modelo"])
    resultados["ranking"] = {
        "por_r2_medio_desc": sorted(
            nomes, key=lambda n: resultados["resumo_por_modelo"][n]["r2"]["mean"], reverse=True
        ),
        "por_rmse_medio_asc": sorted(
            nomes, key=lambda n: resultados["resumo_por_modelo"][n]["rmse"]["mean"]
        ),
        "por_mape_medio_asc": sorted(
            nomes, key=lambda n: resultados["resumo_por_modelo"][n]["mape"]["mean"]
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return resultados


def imprimir_resumo(resultados: dict) -> None:
    print("\nRESULTADO AGREGADO — médias das 5 repetições")
    print("=" * 78)
    print(f"{'Modelo':<20} {'R² médio':>12} {'RMSE médio':>14} {'MAPE médio (%)':>16}")
    print("-" * 78)
    for nome, resumo in resultados["resumo_por_modelo"].items():
        print(
            f"{nome:<20} "
            f"{resumo['r2']['mean']:>12.4f} "
            f"{resumo['rmse']['mean']:>14.4f} "
            f"{resumo['mape']['mean']:>16.4f}"
        )
    print("=" * 78)
    print("Ranking por R² médio: " + " > ".join(resultados["ranking"]["por_r2_medio_desc"]))
    print("Ranking por RMSE médio: " + " < ".join(resultados["ranking"]["por_rmse_medio_asc"]))
    print("Ranking por MAPE médio: " + " < ".join(resultados["ranking"]["por_mape_medio_asc"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compara quatro modelos de ML em cinco sementes.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if not args.data.exists():
        parser.error(f"Arquivo de dados não encontrado: {args.data}")
    resultados = executar(args.data, args.output, SEEDS)
    imprimir_resumo(resultados)
    print(f"\nJSON salvo em: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
