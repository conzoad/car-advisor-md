"""Модели-кандидаты для сравнения. Все обучаются на log(цены): ошибки становятся относительными,
а распределение цены — почти симметричным. На выходе TransformedTargetRegressor возвращает евро."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler, TargetEncoder,
)

from car_advisor.config import RANDOM_STATE
from car_advisor.ml.features import CAT_FEATURES, FeatureBuilder

MODEL_TITLES = {
    "ridge": "Ridge-регрессия (сплайны + one-hot)",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}


class CatBoostPriceRegressor(RegressorMixin, BaseEstimator):
    """Обёртка CatBoost в стиле scikit-learn: категориальные колонки определяются при fit.
    Нужна, потому что clone() в scikit-learn ≥ 1.9 не принимает CatBoostRegressor с cat_features."""

    def __init__(self, iterations: int = 2000, learning_rate: float = 0.06, depth: int = 8,
                 l2_leaf_reg: float = 3.0, random_state: int = RANDOM_STATE, thread_count: int = -1):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state
        self.thread_count = thread_count

    def fit(self, X: pd.DataFrame, y):
        self.cat_features_ = [c for c in X.columns if c in CAT_FEATURES]
        self.model_ = CatBoostRegressor(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, loss_function="RMSE", cat_features=self.cat_features_,
            random_seed=self.random_state, thread_count=self.thread_count, verbose=0, allow_writing_files=False,
        )
        self.model_.fit(X, y)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(X)


def _target_encoder() -> TargetEncoder:
    return TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))


def _log_target(pipeline: Pipeline) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp, check_inverse=False)


def ridge_model() -> TransformedTargetRegressor:
    """Линейный бейзлайн: нелинейность возраста и пробега — через сплайны, модель — target encoding."""
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    prep = ColumnTransformer([
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False),
         ["make", "style", "fuel_type", "transmission"]),
        ("te", _target_encoder(), ["model"]),
        ("age", SplineTransformer(n_knots=8, degree=3), ["age"]),
        ("dist", Pipeline([("log", log1p), ("spline", SplineTransformer(n_knots=6, degree=3))]), ["distance_km"]),
        ("engine", StandardScaler(), ["engine_cc"]),
        ("kmy", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), ["km_per_year"]),
    ])
    return _log_target(Pipeline([("features", FeatureBuilder()), ("prep", prep), ("model", Ridge(alpha=1.0))]))


def random_forest_model() -> TransformedTargetRegressor:
    prep = ColumnTransformer([
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         ["make", "style", "fuel_type", "transmission"]),
        ("te", _target_encoder(), ["model"]),
    ], remainder="passthrough", verbose_feature_names_out=False)
    forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                   n_jobs=-1, random_state=RANDOM_STATE)
    return _log_target(Pipeline([("features", FeatureBuilder()), ("prep", prep), ("model", forest)]))


def lightgbm_model() -> TransformedTargetRegressor:
    """Градиентный бустинг с нативной обработкой категорий (pandas category)."""
    booster = LGBMRegressor(
        n_estimators=1500, learning_rate=0.03, num_leaves=63, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        cat_smooth=10, cat_l2=10, random_state=RANDOM_STATE, verbose=-1,
    )
    return _log_target(Pipeline([("features", FeatureBuilder(category_dtype=True)), ("model", booster)]))


def catboost_model() -> TransformedTargetRegressor:
    """CatBoost: упорядоченный target encoding категорий «из коробки» — сильный выбор для
    табличных данных с высокой кардинальностью (≈900 моделей авто)."""
    return _log_target(Pipeline([("features", FeatureBuilder()), ("model", CatBoostPriceRegressor())]))


def make_candidates() -> dict[str, TransformedTargetRegressor]:
    return {
        "ridge": ridge_model(),
        "random_forest": random_forest_model(),
        "lightgbm": lightgbm_model(),
        "catboost": catboost_model(),
    }
