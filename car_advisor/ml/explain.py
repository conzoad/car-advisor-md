"""Explainable AI: SHAP-значения для глобальной важности признаков и объяснения отдельной оценки.

Модель предсказывает log(цены), поэтому SHAP-вклады аддитивны в логарифмах:
    log(цена) = база + φ_марка + φ_возраст + ...
    цена      = e^база × e^φ_марка × e^φ_возраст × ...
Каждый признак действует на цену мультипликативно: e^φ − 1 — это «+12%» или «−30%».
Для водопадной диаграммы в евро признаки применяются по убыванию |φ|: сумма шагов в евро
в точности равна (оценка − базовая цена).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from car_advisor import fmt
from car_advisor.ml.features import FEATURE_LABELS, format_feature_value


class PriceExplainer:
    """Точные TreeSHAP-вклады для бустингов и леса; для линейной модели — вклад coef·(x − x̄)."""

    def __init__(self, model: TransformedTargetRegressor, background: pd.DataFrame | None = None):
        self.pipeline = model.regressor_
        self.features = self.pipeline.named_steps["features"]
        self.feature_names = list(self.features.get_feature_names_out())
        self.labels = {**FEATURE_LABELS, **getattr(self.features, "extra_labels", {})}
        self.estimator = self.pipeline.steps[-1][1]
        self.kind = type(self.estimator).__name__
        self._tree_explainer = None
        self._linear_mean = None
        if self.kind == "Ridge":
            if background is None:
                raise ValueError("Для линейной модели нужен background — выборка обучающих данных")
            prep = self.pipeline.named_steps["prep"]
            self._linear_mean = np.asarray(prep.transform(self.features.transform(background))).mean(axis=0)

    def shap_values(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float, pd.DataFrame]:
        """→ (SHAP-вклады в log-пространстве [n × признаки], базовое значение, признаки)."""
        Xf = self.features.transform(X)
        if self.kind == "CatBoostPriceRegressor":
            from catboost import Pool
            pool = Pool(Xf, cat_features=self.estimator.cat_features_)
            raw = self.estimator.model_.get_feature_importance(pool, type="ShapValues")
            values, base = raw[:, :-1], float(raw[0, -1])
            columns = list(Xf.columns)
        elif self.kind == "LGBMRegressor":
            raw = self.estimator.predict(Xf, pred_contrib=True)
            values, base = raw[:, :-1], float(raw[0, -1])
            columns = list(Xf.columns)
        elif self.kind == "RandomForestRegressor":
            import shap
            prep = self.pipeline.named_steps["prep"]
            Xt = prep.transform(Xf)
            if self._tree_explainer is None:
                self._tree_explainer = shap.TreeExplainer(self.estimator)
            values = self._tree_explainer.shap_values(np.asarray(Xt, dtype=float), check_additivity=False)
            base = float(np.ravel(self._tree_explainer.expected_value)[0])
            columns = list(prep.get_feature_names_out())
        elif self.kind == "Ridge":
            prep = self.pipeline.named_steps["prep"]
            Xt = np.asarray(prep.transform(Xf))
            contrib = (Xt - self._linear_mean) * self.estimator.coef_
            groups = self._linear_groups(prep)
            values = np.column_stack([contrib[:, idx].sum(axis=1) for idx in groups.values()])
            base = float(self.estimator.intercept_ + self._linear_mean @ self.estimator.coef_)
            columns = list(groups.keys())
        else:
            raise NotImplementedError(f"SHAP для {self.kind} не реализован")
        phi = pd.DataFrame(values, columns=columns, index=X.index)[self.feature_names]
        return phi, base, Xf

    @staticmethod
    def _linear_groups(prep) -> dict[str, list[int]]:
        """Сопоставляет выходные колонки ColumnTransformer исходным признакам (one-hot → признак)."""
        groups: dict[str, list[int]] = {f: [] for f in list(prep.feature_names_in_)}
        pos = 0
        for _, transformer, cols in prep.transformers_:
            if transformer == "drop":
                continue
            names = transformer.get_feature_names_out(cols) if hasattr(transformer, "get_feature_names_out") else cols
            for name in names:
                source = cols[0] if len(cols) == 1 else max((c for c in cols if str(name).startswith(c)), key=len)
                groups[source].append(pos)
                pos += 1
        return groups

    def explain(self, X: pd.DataFrame, top_k: int | None = None) -> list[dict[str, Any]]:
        """Объяснение каждой строки: базовая цена, оценка и вклад признаков (в %, и в евро по шагам)."""
        phi, base, Xf = self.shap_values(X)
        base_price = float(np.exp(base))
        results = []
        for idx in X.index:
            row_phi = phi.loc[idx]
            order = row_phi.abs().sort_values(ascending=False).index
            current = base_price
            factors = []
            for feature in order:
                value = float(row_phi[feature])
                new = current * np.exp(value)
                factors.append({
                    "feature": feature,
                    "label": self.labels.get(feature, feature),
                    "value": format_feature_value(feature, Xf.loc[idx, feature]),
                    "shap": value,
                    "effect_pct": float(np.exp(value) - 1),
                    "effect_eur": float(new - current),
                })
                current = new
            if top_k is not None and len(factors) > top_k:
                rest = factors[top_k:]
                rest_shap = sum(f["shap"] for f in rest)
                factors = factors[:top_k] + [{
                    "feature": "other", "label": "Прочие признаки", "value": "",
                    "shap": rest_shap, "effect_pct": float(np.exp(rest_shap) - 1),
                    "effect_eur": float(sum(f["effect_eur"] for f in rest)),
                }]
            results.append({"base_price": base_price, "prediction": float(current), "factors": factors})
        return results


def describe_factor(factor: dict[str, Any]) -> str:
    """Текстовое объяснение вклада признака."""
    direction = "повышает" if factor["shap"] > 0 else "снижает"
    value = f" ({factor['value']})" if factor["value"] else ""
    sign = "+" if factor["effect_eur"] >= 0 else "−"
    return (f"{factor['label']}{value} {direction} цену на {abs(factor['effect_pct']):.0%} "
            f"(≈ {sign}{fmt.eur(abs(factor['effect_eur']))})")


def global_importance(phi: pd.DataFrame, labels: dict[str, str] | None = None) -> pd.DataFrame:
    """Глобальная важность = среднее |SHAP| по выборке."""
    labels = {**FEATURE_LABELS, **(labels or {})}
    imp = phi.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({
        "feature": imp.index,
        "label": [labels.get(f, f) for f in imp.index],
        "mean_abs_shap": imp.values,
        "typical_effect_pct": np.exp(imp.values) - 1,
    })
