"""Мониторинг дрейфа данных и качества модели.

* PSI (Population Stability Index) по каждому признаку: < 0.1 — стабильно, 0.1–0.25 — умеренный сдвиг,
  > 0.25 — дрейф;
* статистические тесты: Колмогорова–Смирнова (числовые) и χ² (категориальные);
* дрейф предсказаний (распределение оценок модели);
* если в новых данных есть фактические цены — деградация качества относительно теста при обучении.

Запуск: python -m car_advisor.monitoring.drift --dataset holdout|scenario|log
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from car_advisor import config
from car_advisor.data import database as db

NUMERIC = ["age", "distance_km", "engine_cc"]
CATEGORICAL = ["make", "style", "fuel_type", "transmission"]
LABELS = {"age": "Возраст", "distance_km": "Пробег", "engine_cc": "Объём двигателя", "make": "Марка",
          "style": "Тип кузова", "fuel_type": "Топливо", "transmission": "Коробка передач",
          "price_eur": "Цена продавца", "prediction": "Оценка модели"}
PSI_MODERATE, PSI_DRIFT = 0.1, 0.25
MIN_SAMPLE = 50
MAX_BIAS = 0.10
EPS = 1e-4


def _status(psi: float) -> str:
    return "drift" if psi > PSI_DRIFT else "moderate" if psi > PSI_MODERATE else "stable"


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref.dropna(), edges)[0] / max(len(ref.dropna()), 1)
    c = np.histogram(cur.dropna(), edges)[0] / max(len(cur.dropna()), 1)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _category_table(ref: pd.Series, cur: pd.Series, top: int = 15) -> pd.DataFrame:
    keep = ref.value_counts().head(top).index
    fold = lambda s: s.where(s.isin(keep), "Другие")  # noqa: E731
    return pd.concat([fold(ref).value_counts().rename("ref"), fold(cur).value_counts().rename("cur")], axis=1).fillna(0)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    table = _category_table(ref, cur)
    r = np.clip(table["ref"] / table["ref"].sum(), EPS, None)
    c = np.clip(table["cur"] / max(table["cur"].sum(), 1), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "listing_year" not in out:
        out["listing_year"] = config.SNAPSHOT_YEAR
    out["age"] = out["listing_year"] - out["year"]
    return out


def load_reference(sample: int = 10_000) -> pd.DataFrame:
    ref = db.read_table("listings")
    return _prepare(ref.sample(min(sample, len(ref)), random_state=config.RANDOM_STATE))


def load_current(dataset: str) -> pd.DataFrame:
    if dataset == "holdout":
        return _prepare(pd.read_csv(config.NEW_LISTINGS_CSV))
    if dataset == "scenario":
        return _prepare(pd.read_csv(config.DRIFT_SCENARIO_CSV))
    if dataset == "log":
        log = db.read_table("predictions_log")
        if log.empty:
            return log
        return _prepare(log.rename(columns={"asking_price_eur": "price_eur_asking"}))
    raise ValueError(f"Неизвестный набор данных: {dataset}")


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, predictor=None) -> dict[str, Any]:
    """Сравнивает распределения признаков, предсказаний и (если есть цены) качество модели."""
    if len(current) < MIN_SAMPLE:
        return {"n_reference": int(len(reference)), "n_current": int(len(current)), "features": [],
                "drifted_features": [], "status": "insufficient",
                "recommendation": f"Недостаточно новых данных для надёжных выводов (нужно ≥ {MIN_SAMPLE}, "
                                  f"есть {len(current)})."}
    features = []
    for col in NUMERIC:
        psi = psi_numeric(reference[col], current[col])
        ks = stats.ks_2samp(reference[col].dropna(), current[col].dropna())
        features.append({"feature": col, "label": LABELS[col], "type": "numeric", "psi": psi, "test": "KS",
                         "statistic": float(ks.statistic), "p_value": float(ks.pvalue), "status": _status(psi),
                         "ref_median": float(reference[col].median()), "cur_median": float(current[col].median())})
    for col in CATEGORICAL:
        psi = psi_categorical(reference[col], current[col])
        table = _category_table(reference[col], current[col])
        chi2 = stats.chi2_contingency(table.T.to_numpy() + 0.5)
        ref_top, cur_top = reference[col].value_counts(normalize=True), current[col].value_counts(normalize=True)
        features.append({"feature": col, "label": LABELS[col], "type": "categorical", "psi": psi, "test": "χ²",
                         "statistic": float(chi2.statistic), "p_value": float(chi2.pvalue), "status": _status(psi),
                         "ref_top": f"{ref_top.index[0]} ({ref_top.iloc[0]:.0%})",
                         "cur_top": f"{cur_top.index[0]} ({cur_top.iloc[0]:.0%})"})

    report: dict[str, Any] = {"n_reference": int(len(reference)), "n_current": int(len(current)), "features": features}

    if predictor is not None:
        pred_ref = reference["fair_price_eur"] if "fair_price_eur" in reference else pd.Series(predictor.predict(reference))
        pred_cur = pd.Series(predictor.predict(current))
        report["prediction_drift"] = {"psi": psi_numeric(pred_ref, pred_cur), "status": _status(psi_numeric(pred_ref, pred_cur)),
                                      "ref_median": float(pred_ref.median()), "cur_median": float(pred_cur.median())}
        if "price_eur" in current:
            y = current["price_eur"].astype(float)
            ape = (pred_cur.to_numpy() - y.to_numpy()) / y.to_numpy()
            baseline = predictor.card["test_metrics"]
            mape = float(np.abs(ape).mean())
            report["performance"] = {
                "mae": float(np.abs(pred_cur.to_numpy() - y.to_numpy()).mean()),
                "mape": mape,
                "median_bias": float(np.median(ape)),
                "baseline_mae": baseline["mae"],
                "baseline_mape": baseline["mape"],
                "mape_change": mape / baseline["mape"] - 1,
            }
            report["target_drift"] = {"psi": psi_numeric(reference["price_eur"], current["price_eur"]),
                                      "ref_median": float(reference["price_eur"].median()),
                                      "cur_median": float(current["price_eur"].median())}

    drifted = [f["label"] for f in features if f["status"] == "drift"]
    perf = report.get("performance")
    # деградация: ошибка выросла > 20% или оценки систематически смещены (изменился уровень цен рынка)
    degraded = perf is not None and (perf["mape_change"] > 0.2 or abs(perf["median_bias"]) > MAX_BIAS)
    report["drifted_features"] = drifted
    if degraded or len(drifted) >= 2:
        report["status"] = "retrain"
        reasons = []
        if drifted:
            reasons.append("дрейф признаков: " + ", ".join(drifted))
        if degraded:
            reasons.append(f"качество на новых данных: MAPE {perf['mape']:.1%} против {perf['baseline_mape']:.1%} "
                           f"при обучении, систематическое смещение оценок {perf['median_bias']:+.0%}")
        report["recommendation"] = "Рекомендуется переобучить модель на свежих данных: " + "; ".join(reasons) + "."
    elif drifted or any(f["status"] == "moderate" for f in features):
        report["status"] = "watch"
        report["recommendation"] = "Есть умеренные сдвиги распределений — продолжать наблюдение."
    else:
        report["status"] = "stable"
        report["recommendation"] = "Распределения стабильны, качество модели в норме."
    return report


def main() -> None:
    from car_advisor.ml.predict import get_predictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["holdout", "scenario", "log"], default="scenario")
    args = parser.parse_args()
    report = drift_report(load_reference(), load_current(args.dataset), get_predictor())
    print(f"Набор: {args.dataset}, объявлений: {report['n_current']:,}")
    for f in report["features"]:
        print(f"  {f['label']:18s} PSI {f['psi']:.3f} ({f['status']}), {f['test']} p={f['p_value']:.3g}")
    if "performance" in report:
        p = report["performance"]
        print(f"  Качество: MAPE {p['mape']:.1%} (при обучении {p['baseline_mape']:.1%}), смещение {p['median_bias']:+.0%}")
    print(f"Статус: {report['status']} — {report['recommendation']}")


if __name__ == "__main__":
    main()
