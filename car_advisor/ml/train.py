"""Обучение и сравнение моделей оценки рыночной цены.

Шаги:
  1. групповое разбиение train/test = 80/20 (GroupShuffleSplit по 8 характеристикам авто — без утечки почти-дубликатов);
  2. 5-fold групповая кросс-валидация (GroupKFold) четырёх моделей на train → выбор лучшей по CV MAE;
  3. подбор гиперпараметров победителя (RandomizedSearchCV, те же групповые фолды);
  4. финальная проверка на test (интервалы откалиброваны на OOF train) + анализ ошибок по сегментам + permutation importance;
  5. out-of-fold оценки (GroupKFold) для всех объявлений в БД → интервалы цены (квантили остатков) и вердикты;
  6. финальная модель на всех данных, SHAP-важность, проверка на отложенных «новых» объявлениях;
  7. всё логируется в MLflow, модель и паспорт модели сохраняются в models/.

Запуск: python -m car_advisor.ml.train [--no-tune] [--quick]
"""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import argparse
import json
import time
import warnings
from datetime import datetime
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_predict, cross_validate

from car_advisor import config, viz
from car_advisor.data import database as db
from car_advisor.data.quality import ALLOWED_FUEL, ALLOWED_STYLE, ALLOWED_TRANSMISSION, vehicle_group_key
from car_advisor.ml.explain import PriceExplainer, global_importance
from car_advisor.ml.features import FEATURE_LABELS, INPUT_COLUMNS, MODEL_FEATURES
from car_advisor.ml.models import MODEL_TITLES, make_candidates
from car_advisor.ml.predict import VERDICTS, classify_deal, deal_score, price_intervals

warnings.filterwarnings("ignore", category=UserWarning)

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "mape": "neg_mean_absolute_percentage_error",
}
PARAM_SPACES: dict[str, dict[str, Any]] = {
    "lightgbm": {
        "regressor__model__num_leaves": randint(31, 160),
        "regressor__model__learning_rate": loguniform(0.015, 0.08),
        "regressor__model__n_estimators": randint(800, 2500),
        "regressor__model__min_child_samples": randint(5, 60),
        "regressor__model__colsample_bytree": uniform(0.5, 0.5),
        "regressor__model__subsample": uniform(0.6, 0.4),
        "regressor__model__reg_lambda": loguniform(0.1, 20),
        "regressor__model__cat_smooth": loguniform(1, 50),
    },
    "catboost": {
        "regressor__model__depth": randint(6, 10),
        "regressor__model__learning_rate": loguniform(0.03, 0.12),
        "regressor__model__l2_leaf_reg": loguniform(1, 10),
        "regressor__model__iterations": randint(1000, 2500),
    },
    "random_forest": {
        "regressor__model__max_features": uniform(0.3, 0.6),
        "regressor__model__min_samples_leaf": randint(1, 6),
        "regressor__model__n_estimators": randint(200, 500),
    },
}
N_ITER = {"lightgbm": 20, "catboost": 6, "random_forest": 8}
PRICE_SEGMENTS = [0, 3_000, 6_000, 10_000, 20_000, np.inf]
AGE_SEGMENTS = [-1, 5, 10, 15, 20, np.inf]
INTERVAL_BINS = 5


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(ape.mean()),
        "medape": float(np.median(ape)),
        "within_10pct": float((ape <= 0.10).mean()),
        "within_20pct": float((ape <= 0.20).mean()),
    }


def model_params(estimator) -> dict[str, Any]:
    params = estimator.get_params()
    return {k.removeprefix("regressor__model__"): v for k, v in params.items()
            if k.startswith("regressor__model__") and isinstance(v, (int, float, str, bool)) and v is not None}


def segment_errors(df: pd.DataFrame, by: pd.Series, name: str) -> list[dict[str, Any]]:
    out = []
    for segment, part in df.groupby(by, observed=True):
        ape = (part["pred"] - part["y"]).abs() / part["y"]
        out.append({"dimension": name, "segment": str(segment), "n": int(len(part)),
                    "mae": float((part["pred"] - part["y"]).abs().mean()),
                    "mape": float(ape.mean()), "medape": float(ape.median())})
    return out


def fit_intervals(y: np.ndarray, oof: np.ndarray, n_bins: int = INTERVAL_BINS) -> dict[str, Any]:
    """Интервалы цены: квантили остатков log(y) − log(ŷ) out-of-fold предсказаний,
    отдельно для каждого ценового сегмента (у дешёвых авто относительный разброс больше)."""
    resid = np.log(y) - np.log(oof)
    edges = np.quantile(oof, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1e9
    idx = np.searchsorted(edges[1:-1], oof)
    quantiles = []
    for b in range(n_bins):
        r = resid[idx == b]
        quantiles.append({f"q{int(q * 100):02d}": float(np.quantile(r, q)) for q in (0.05, 0.25, 0.75, 0.95)})
    return {"bin_edges": [float(e) for e in edges], "quantiles": quantiles, "method": "OOF residual quantiles by price bin"}


def interval_coverage(y, pred, intervals) -> dict[str, float]:
    b = price_intervals(pred, intervals)
    y = np.asarray(y, float)
    return {"coverage50": float(((y >= b["low50"]) & (y <= b["high50"])).mean()),
            "coverage90": float(((y >= b["low90"]) & (y <= b["high90"])).mean())}


# ---------- графики ----------

def plot_comparison(comparison: pd.DataFrame, best: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    data = comparison.sort_values("cv_mae", ascending=False)
    colors = [viz.SERIES[0] if n == best else viz.AXIS for n in data["name"]]
    titles = [MODEL_TITLES[n] for n in data["name"]]
    axes[0].barh(titles, data["cv_mae"], color=colors, height=0.55)
    axes[0].set_title("MAE на кросс-валидации, €")
    axes[1].barh(titles, data["cv_mape"] * 100, color=colors, height=0.55)
    axes[1].set_title("MAPE на кросс-валидации, %")
    axes[1].set_yticklabels([])
    for ax, values, fmt in [(axes[0], data["cv_mae"], "{:,.0f} €"), (axes[1], data["cv_mape"] * 100, "{:.1f}%")]:
        ax.grid(axis="y", visible=False)
        for i, v in enumerate(values):
            ax.text(v, i, " " + fmt.format(v).replace(",", " "), va="center", fontsize=9, color=viz.INK_SECONDARY)
        ax.margins(x=0.18)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pred_vs_actual(y, pred, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, pred, s=8, alpha=0.25, color=viz.SERIES[0], edgecolors="none")
    lo, hi = np.min([y.min(), pred.min()]), np.max([y.max(), pred.max()])
    ax.plot([lo, hi], [lo, hi], color=viz.INK_SECONDARY, linewidth=1)
    ax.set(xscale="log", yscale="log", xlabel="Фактическая цена, €", ylabel="Оценка модели, €",
           title="Оценка vs факт (тестовая выборка)")
    fig.savefig(path)
    plt.close(fig)


def plot_error_distribution(y, pred, path) -> None:
    err = (pred - y) / y * 100
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(np.clip(err, -100, 150), bins=80, color=viz.SERIES[0], edgecolor=viz.SURFACE, linewidth=0.4)
    ax.axvline(0, color=viz.INK_SECONDARY, linewidth=1)
    ax.set(xlabel="Ошибка оценки, % от фактической цены", ylabel="Объявлений",
           title="Распределение относительной ошибки (тестовая выборка)")
    fig.savefig(path)
    plt.close(fig)


def plot_importance(df: pd.DataFrame, value_col: str, title: str, xlabel: str, path, err_col: str | None = None) -> None:
    data = df.sort_values(value_col)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(data["label"], data[value_col], xerr=data[err_col] if err_col else None,
            color=viz.SERIES[0], height=0.55, error_kw={"ecolor": viz.INK_SECONDARY, "elinewidth": 1})
    ax.grid(axis="y", visible=False)
    ax.set(title=title, xlabel=xlabel)
    fig.savefig(path)
    plt.close(fig)


def plot_shap_beeswarm(phi: pd.DataFrame, Xf: pd.DataFrame, path) -> None:
    import shap
    data = Xf[MODEL_FEATURES].copy()
    for col in data.columns:
        if not pd.api.types.is_numeric_dtype(data[col]):
            data[col] = np.nan
    explanation = shap.Explanation(values=phi[MODEL_FEATURES].to_numpy(), data=data.to_numpy(dtype=float),
                                   feature_names=[FEATURE_LABELS[f] for f in MODEL_FEATURES])
    plt.figure()
    with warnings.catch_warnings():  # у категориальных признаков нет числовой шкалы цвета (серые точки)
        warnings.simplefilter("ignore", RuntimeWarning)
        shap.plots.beeswarm(explanation, max_display=len(MODEL_FEATURES), show=False, plot_size=(8, 4.2))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP-вклад в log(цены): > 0 — повышает цену, < 0 — снижает")
    fig.axes[0].set_title("SHAP: вклад признаков (серые — категориальные признаки)")
    colorbar = fig.axes[-1]
    colorbar.set_ylabel("Значение признака")
    colorbar.set_yticklabels(["Низкое", "Высокое"])
    fig.savefig(path)
    plt.close("all")


# ---------- основной пайплайн ----------

def main(tune: bool = True, quick: bool = False) -> dict[str, Any]:
    import mlflow

    started = time.time()
    viz.use_matplotlib_style()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    market = db.read_table("listings")
    if market.empty:
        raise SystemExit("Таблица listings пуста — сначала выполните: python -m car_advisor.data.quality")
    X = market[INPUT_COLUMNS + ["listing_year"]]
    y = market["price_eur"].astype(float)
    groups = vehicle_group_key(market)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_STATE)
    train_pos, test_pos = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_pos], X.iloc[test_pos]
    y_train, y_test = y.iloc[train_pos], y.iloc[test_pos]
    groups_train, groups_test = groups.iloc[train_pos], groups.iloc[test_pos]
    train_test_overlap = int(len(set(groups_train) & set(groups_test)))
    assert train_test_overlap == 0, f"Утечка групп между train и test: {train_test_overlap}"
    folds = GroupKFold(n_splits=3 if quick else 5, shuffle=True, random_state=config.RANDOM_STATE)
    print(f"Данные: {len(market):,} объявлений ({groups.nunique():,} уник. авто) → "
          f"train {len(X_train):,} / test {len(X_test):,} (GroupShuffleSplit + GroupKFold, пересечение групп = 0)")

    # 1-2. Сравнение моделей
    candidates = make_candidates()
    rows, fitted = [], {}
    for name, estimator in candidates.items():
        t0 = time.time()
        cv = cross_validate(clone(estimator), X_train, y_train, groups=groups_train, cv=folds, scoring=SCORING, n_jobs=1)
        model = clone(estimator).fit(X_train, y_train)
        test = regression_metrics(y_test, model.predict(X_test))
        row = {
            "name": name, "title": MODEL_TITLES[name],
            "cv_mae": -cv["test_mae"].mean(), "cv_mae_std": cv["test_mae"].std(),
            "cv_rmse": -cv["test_rmse"].mean(), "cv_r2": cv["test_r2"].mean(), "cv_mape": -cv["test_mape"].mean(),
            **{f"test_{k}": v for k, v in test.items()},
            "fit_seconds": time.time() - t0,
        }
        rows.append(row)
        fitted[name] = model
        with mlflow.start_run(run_name=f"cv_{name}"):
            mlflow.set_tags({"stage": "comparison", "model": name, "split": "group"})
            mlflow.log_params(model_params(estimator))
            mlflow.log_metrics({k: float(v) for k, v in row.items() if isinstance(v, (int, float, np.floating))})
        print(f"  {MODEL_TITLES[name]:38s} CV MAE {row['cv_mae']:7,.0f} € ± {row['cv_mae_std']:4,.0f}  "
              f"MAPE {row['cv_mape']:.1%}  R² {row['cv_r2']:.3f}  ({row['fit_seconds']:.0f} с)")
    comparison = pd.DataFrame(rows)
    best_name = comparison.loc[comparison["cv_mae"].idxmin(), "name"]
    print(f"Лучшая модель по CV MAE: {MODEL_TITLES[best_name]}")

    # 3. Подбор гиперпараметров победителя
    best_estimator = clone(candidates[best_name])
    tuning: dict[str, Any] = {"performed": False}
    if tune and not quick and best_name in PARAM_SPACES:
        search = RandomizedSearchCV(clone(candidates[best_name]), PARAM_SPACES[best_name], n_iter=N_ITER[best_name],
                                    scoring="neg_mean_absolute_error", cv=folds, random_state=config.RANDOM_STATE,
                                    n_jobs=1, refit=False)
        search.fit(X_train, y_train, groups=groups_train)
        default_mae = float(comparison.loc[comparison["name"] == best_name, "cv_mae"].iloc[0])
        tuned_mae = float(-search.best_score_)
        tuning = {"performed": True, "n_iter": N_ITER[best_name], "default_cv_mae": default_mae,
                  "tuned_cv_mae": tuned_mae,
                  "best_params": {k.removeprefix("regressor__model__"): (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
                                  for k, v in search.best_params_.items()},
                  "accepted": tuned_mae < default_mae}
        if tuning["accepted"]:
            best_estimator.set_params(**search.best_params_)
        with mlflow.start_run(run_name=f"tuning_{best_name}"):
            mlflow.set_tags({"stage": "tuning", "model": best_name, "split": "group"})
            mlflow.log_params(tuning["best_params"])
            mlflow.log_metrics({"default_cv_mae": default_mae, "tuned_cv_mae": tuned_mae})
        print(f"Тюнинг ({N_ITER[best_name]} конфигураций): CV MAE {default_mae:,.0f} → {tuned_mae:,.0f} € "
              f"({'принят' if tuning['accepted'] else 'отклонён'})")

    # 4. Финальная проверка на test (калибровка интервалов строго на OOF train — без утечки test)
    model_train = clone(best_estimator).fit(X_train, y_train)
    pred_test = model_train.predict(X_test)
    test_metrics = regression_metrics(y_test, pred_test)
    train_oof = cross_val_predict(clone(best_estimator), X_train, y_train, groups=groups_train, cv=folds, n_jobs=1)
    train_intervals = fit_intervals(y_train.to_numpy(), train_oof)
    test_cov = interval_coverage(y_test, pred_test, train_intervals)
    err = pd.DataFrame({"y": y_test.to_numpy(), "pred": pred_test,
                        "age": (X_test["listing_year"] - X_test["year"]).to_numpy(),
                        "fuel": X_test["fuel_type"].to_numpy()})
    segments = (segment_errors(err, pd.cut(err["y"], PRICE_SEGMENTS, labels=["<3k €", "3–6k €", "6–10k €", "10–20k €", ">20k €"]), "price")
                + segment_errors(err, pd.cut(err["age"], AGE_SEGMENTS, labels=["0–5 лет", "6–10 лет", "11–15 лет", "16–20 лет", "21+ лет"]), "age")
                + segment_errors(err, err["fuel"], "fuel_type"))
    perm_sample = X_test.sample(min(3000, len(X_test)), random_state=config.RANDOM_STATE)
    perm = permutation_importance(model_train, perm_sample, y_test.loc[perm_sample.index], n_repeats=5,
                                  scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE, n_jobs=1)
    raw_labels = {"make": "Марка", "model": "Модель", "year": "Год выпуска", "style": "Тип кузова",
                  "distance_km": "Пробег", "engine_cc": "Объём двигателя", "fuel_type": "Топливо",
                  "transmission": "Коробка передач"}
    perm_df = pd.DataFrame({"feature": perm_sample.columns, "mean": perm.importances_mean, "std": perm.importances_std})
    perm_df = perm_df[perm_df["feature"].isin(raw_labels)].assign(label=lambda d: d["feature"].map(raw_labels))
    perm_df = perm_df.sort_values("mean", ascending=False)

    # 5. Out-of-fold оценки (GroupKFold) → интервалы и вердикты для объявлений в БД
    oof = cross_val_predict(clone(best_estimator), X, y, groups=groups, cv=folds, n_jobs=1)
    intervals = fit_intervals(y.to_numpy(), oof)
    bounds = price_intervals(oof, intervals)
    valuations = pd.DataFrame({
        "id": market["id"], "fair_price_eur": oof.round(0),
        "price_low50": bounds["low50"].round(0), "price_high50": bounds["high50"].round(0),
        "price_low90": bounds["low90"].round(0), "price_high90": bounds["high90"].round(0),
        "deal_pct": ((oof - y) / oof).round(4), "deal_score": deal_score(oof, y.to_numpy(), intervals).round(3),
        "verdict": classify_deal(y.to_numpy(), bounds),
    })
    db.update_listing_valuations(valuations)
    oof_metrics = regression_metrics(y, oof)

    # 6. Финальная модель на всех данных
    final_model = clone(best_estimator).fit(X, y)
    version = f"{best_name}-{datetime.now():%Y%m%d-%H%M}"
    joblib.dump(final_model, config.MODEL_PATH, compress=3)

    explainer = PriceExplainer(final_model, background=market.sample(2000, random_state=config.RANDOM_STATE))
    shap_rows = market.sample(min(2000, len(market)), random_state=config.RANDOM_STATE)
    phi, base, Xf = explainer.shap_values(shap_rows[INPUT_COLUMNS + ["listing_year"]])
    shap_imp = global_importance(phi)
    shap_frame = pd.concat([phi.add_prefix("shap_"), Xf.astype({c: str for c in Xf.columns if Xf[c].dtype.name in ("category", "object", "str", "string")})], axis=1)
    shap_frame["base_value"] = base
    shap_frame.to_parquet(config.SHAP_SAMPLE_PATH, index=False)

    holdout_metrics: dict[str, Any] = {}
    holdout_overlap = 0
    if config.NEW_LISTINGS_CSV.exists():
        holdout = pd.read_csv(config.NEW_LISTINGS_CSV)
        holdout_overlap = int(len(set(groups) & set(vehicle_group_key(holdout))))
        pred_holdout = final_model.predict(holdout[INPUT_COLUMNS + ["listing_year"]])
        holdout_metrics = {**regression_metrics(holdout["price_eur"], pred_holdout),
                           **interval_coverage(holdout["price_eur"], pred_holdout, intervals), "n": int(len(holdout))}

    # Графики
    fig_paths = {
        "comparison": config.FIGURES_DIR / "model_comparison.png",
        "pred_vs_actual": config.FIGURES_DIR / "pred_vs_actual.png",
        "errors": config.FIGURES_DIR / "error_distribution.png",
        "shap_importance": config.FIGURES_DIR / "shap_importance.png",
        "shap_beeswarm": config.FIGURES_DIR / "shap_beeswarm.png",
        "permutation": config.FIGURES_DIR / "permutation_importance.png",
    }
    plot_comparison(comparison, best_name, fig_paths["comparison"])
    plot_pred_vs_actual(y_test.to_numpy(), pred_test, fig_paths["pred_vs_actual"])
    plot_error_distribution(y_test.to_numpy(), pred_test, fig_paths["errors"])
    plot_importance(shap_imp, "mean_abs_shap", "Глобальная важность признаков (среднее |SHAP|)",
                    "Среднее |вклад| в log(цены)", fig_paths["shap_importance"])
    plot_importance(perm_df, "mean", "Permutation importance (тестовая выборка)",
                    "Рост MAE при перемешивании признака, €", fig_paths["permutation"], err_col="std")
    plot_shap_beeswarm(phi, Xf, fig_paths["shap_beeswarm"])

    # Паспорт модели
    models_by_make = market.groupby("make")["model"].apply(lambda s: sorted(s.unique())).to_dict()
    age = market["listing_year"] - market["year"]
    card = {
        "version": version,
        "model_name": best_name,
        "model_title": MODEL_TITLES[best_name],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "target": "price_eur (обучение на log-цене)",
        "features": MODEL_FEATURES,
        "data": {"source": config.KAGGLE_DATASET_URL, "snapshot_year": config.SNAPSHOT_YEAR,
                 "rows_market": int(len(market)), "rows_train": int(len(X_train)), "rows_test": int(len(X_test)),
                 "cv_folds": folds.get_n_splits(),
                 "split_method": "GroupShuffleSplit + GroupKFold (8 признаков авто)",
                 "unique_groups_market": int(groups.nunique()),
                 "train_test_group_overlap": train_test_overlap,
                 "market_holdout_group_overlap": holdout_overlap},
        "selection_metric": "cv_mae",
        "params": model_params(best_estimator),
        "comparison": json.loads(comparison.to_json(orient="records")),
        "tuning": tuning,
        "test_metrics": test_metrics,
        "test_interval_coverage": test_cov,
        "oof_metrics": oof_metrics,
        "holdout_metrics": holdout_metrics,
        "segments": segments,
        "intervals": intervals,
        "permutation_importance": json.loads(perm_df.to_json(orient="records")),
        "shap_importance": json.loads(shap_imp.to_json(orient="records")),
        "shap_base_price": float(np.exp(base)),
        "verdict_distribution": {VERDICTS[k]["label"]: int(v) for k, v in valuations["verdict"].value_counts().items()},
        "categories": {
            "make": sorted(market["make"].unique()),
            "models_by_make": models_by_make,
            "style": [s for s in ALLOWED_STYLE if s in set(market["style"])],
            "fuel_type": [f for f in ALLOWED_FUEL if f in set(market["fuel_type"])],
            "transmission": ALLOWED_TRANSMISSION,
        },
        "numeric_ranges": {
            "year": [int(market["year"].min()), int(market["year"].max())],
            "age": [int(age.min()), int(age.max())],
            "distance_km": [float(market["distance_km"].quantile(0.01)), float(market["distance_km"].quantile(0.99))],
            "engine_cc": [float(market["engine_cc"].min()), float(market["engine_cc"].max())],
            "price_eur": [float(y.quantile(0.01)), float(y.quantile(0.99))],
        },
        "figures": {k: str(v.relative_to(config.ROOT)) for k, v in fig_paths.items()},
        "training_seconds": round(time.time() - started, 1),
    }
    config.MODEL_CARD_PATH.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=f"final_{best_name}"):
        mlflow.set_tags({"stage": "final", "model": best_name, "version": version})
        mlflow.log_params(card["params"])
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({f"holdout_{k}": float(v) for k, v in holdout_metrics.items()})
        mlflow.log_metrics(card["test_interval_coverage"])
        mlflow.log_artifact(str(config.MODEL_CARD_PATH))
        for path in fig_paths.values():
            mlflow.log_artifact(str(path), artifact_path="figures")
        if config.QUALITY_REPORT_JSON.exists():
            mlflow.log_artifact(str(config.QUALITY_REPORT_JSON))
        try:
            import mlflow.sklearn
            import skops.io as sio

            # MLflow сериализует модель через skops: явно доверяем только типам нашей собственной модели
            trusted = sio.get_untrusted_types(data=sio.dumps(final_model))
            mlflow.sklearn.log_model(final_model, name="model", input_example=X.head(3), skops_trusted_types=trusted)
        except Exception as exc:  # логирование модели в MLflow — бонус, не должно ломать обучение
            print(f"MLflow: модель не залогирована ({exc})")

    print(f"\nТест ({len(X_test):,}): MAE {test_metrics['mae']:,.0f} €, MAPE {test_metrics['mape']:.1%}, "
          f"R² {test_metrics['r2']:.3f}, в пределах ±20%: {test_metrics['within_20pct']:.0%}")
    if holdout_metrics:
        print(f"Новые объявления ({holdout_metrics['n']:,}): MAE {holdout_metrics['mae']:,.0f} €, "
              f"MAPE {holdout_metrics['mape']:.1%}; покрытие интервалов 50%/90%: "
              f"{holdout_metrics['coverage50']:.0%}/{holdout_metrics['coverage90']:.0%}")
    print(f"Модель: {config.MODEL_PATH} ({version}), обучение заняло {card['training_seconds']:.0f} с")
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-tune", action="store_true", help="без подбора гиперпараметров")
    parser.add_argument("--quick", action="store_true", help="быстрый режим: 3 фолда, без тюнинга")
    args = parser.parse_args()
    main(tune=not args.no_tune, quick=args.quick)
