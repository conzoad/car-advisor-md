import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

from car_advisor import config, fmt, viz
from car_advisor.ml.features import FEATURE_LABELS, NUM_FEATURES

ui.page_header("Модели и объяснимость (XAI)", "Сравнение моделей, качество на тесте и на новых данных, "
               "глобальная важность признаков (SHAP, permutation importance)")
if not ui.model_ready():
    st.stop()

card = ui.predictor().card
comparison = pd.DataFrame(card["comparison"])
best = card["model_name"]

st.subheader("Сравнение моделей")
st.caption(f"{card['data']['cv_folds']}-fold групповая кросс-валидация (GroupKFold по 8 характеристикам авто) на обучающей выборке "
           f"({fmt.num(card['data']['rows_train'])} объявлений) и проверка на отложенном тесте ({fmt.num(card['data']['rows_test'])}, "
           f"пересечение групп = {card['data'].get('train_test_group_overlap', 0)}). Критерий выбора — MAE на кросс-валидации.")
view = comparison.assign(
    best=lambda d: np.where(d["name"] == best, "★", ""),
    cv_mape=lambda d: d["cv_mape"] * 100, test_mape=lambda d: d["test_mape"] * 100,
)[["best", "title", "cv_mae", "cv_mae_std", "cv_rmse", "cv_r2", "cv_mape", "test_mae", "test_r2", "test_mape",
   "fit_seconds"]]
st.dataframe(view, hide_index=True, column_config={
    "best": "", "title": "Модель",
    "cv_mae": st.column_config.NumberColumn("CV MAE, €", format="%.0f"),
    "cv_mae_std": st.column_config.NumberColumn("± std", format="%.0f"),
    "cv_rmse": st.column_config.NumberColumn("CV RMSE, €", format="%.0f"),
    "cv_r2": st.column_config.NumberColumn("CV R²", format="%.3f"),
    "cv_mape": st.column_config.NumberColumn("CV MAPE", format="%.1f%%"),
    "test_mae": st.column_config.NumberColumn("Тест MAE, €", format="%.0f"),
    "test_r2": st.column_config.NumberColumn("Тест R²", format="%.3f"),
    "test_mape": st.column_config.NumberColumn("Тест MAPE", format="%.1f%%"),
    "fit_seconds": st.column_config.NumberColumn("Время, с", format="%.0f"),
})
tuning = card.get("tuning", {})
if tuning.get("performed"):
    st.caption(f"Подбор гиперпараметров {card['model_title']} (RandomizedSearchCV, {tuning['n_iter']} конфигураций): "
               f"CV MAE {fmt.eur(tuning['default_cv_mae'])} → {fmt.eur(tuning['tuned_cv_mae'])}"
               f" — {'принят' if tuning['accepted'] else 'отклонён'}.")

st.subheader(f"Итоговая модель: {card['model_title']}")
test, holdout = card["test_metrics"], card.get("holdout_metrics", {})
k = st.columns(5)
k[0].metric("MAE (тест)", fmt.eur(test["mae"]), border=True)
k[1].metric("MAPE (тест)", f"{test['mape']:.1%}", border=True)
k[2].metric("Медианная ошибка", f"{test['medape']:.1%}", border=True, help="Медиана |оценка − цена| / цена")
k[3].metric("R² (тест)", f"{test['r2']:.3f}", border=True)
k[4].metric("Ошибка ≤ 20%", f"{test['within_20pct']:.0%}", border=True)
if holdout:
    st.caption(f"Новые объявления, не участвовавшие в обучении ({fmt.num(holdout['n'])}): MAE {fmt.eur(holdout['mae'])}, "
               f"MAPE {holdout['mape']:.1%}; фактическое покрытие интервалов 50% / 90%: "
               f"{holdout['coverage50']:.0%} / {holdout['coverage90']:.0%}.")

segments = pd.DataFrame(card["segments"])
names = {"price": "Ценовой сегмент", "age": "Возраст", "fuel_type": "Топливо"}
cols = st.columns(3)
for col, (dim, title) in zip(cols, names.items()):
    part = segments[segments["dimension"] == dim]
    labels = [ui.FUEL_RU.get(s, s) for s in part["segment"]] if dim == "fuel_type" else part["segment"]
    fig = go.Figure(go.Bar(x=part["medape"] * 100, y=labels, orientation="h", marker=dict(color=viz.SERIES[0]),
                           customdata=part["n"], hovertemplate="%{y}: %{x:.1f}% (n=%{customdata})<extra></extra>"))
    fig.update_layout(**viz.plotly_layout(height=260, title=f"Медианная ошибка: {title.lower()}"))
    fig.update_xaxes(ticksuffix="%")
    col.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
st.caption("Точнее всего модель оценивает автомобили 6–20 тыс. € и возрастом до 10 лет; у старых и дешёвых машин цена "
           "сильно зависит от состояния, которого нет в данных.")

st.subheader("Глобальная важность признаков")
c1, c2 = st.columns(2)
shap_imp = pd.DataFrame(card["shap_importance"]).sort_values("mean_abs_shap")
fig = go.Figure(go.Bar(x=shap_imp["mean_abs_shap"], y=shap_imp["label"], orientation="h",
                       marker=dict(color=viz.SERIES[0]), customdata=shap_imp["typical_effect_pct"] * 100,
                       hovertemplate="%{y}: среднее |SHAP| %{x:.3f} (≈ %{customdata:.0f}% цены)<extra></extra>"))
fig.update_layout(**viz.plotly_layout(height=340, title="SHAP: средний |вклад| в log(цены)"))
c1.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
perm = pd.DataFrame(card["permutation_importance"]).sort_values("mean")
fig = go.Figure(go.Bar(x=perm["mean"], y=perm["label"], orientation="h", marker=dict(color=viz.SERIES[0]),
                       error_x=dict(type="data", array=perm["std"], color=viz.MUTED, thickness=1),
                       hovertemplate="%{y}: +%{x:,.0f} € к MAE<extra></extra>"))
fig.update_layout(**viz.plotly_layout(height=340, title="Permutation importance: рост MAE, €"))
c2.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

st.subheader("Как признак влияет на цену (SHAP dependence)")
shap_df = pd.read_parquet(config.SHAP_SAMPLE_PATH) if config.SHAP_SAMPLE_PATH.exists() else None
if shap_df is not None:
    feature = st.segmented_control("Признак", NUM_FEATURES, default="age", format_func=FEATURE_LABELS.get,
                                   required=True)
    x = shap_df[feature].astype(float)
    effect = (np.exp(shap_df[f"shap_{feature}"]) - 1) * 100
    fig = go.Figure(go.Scattergl(x=x, y=effect, mode="markers", marker=dict(size=5, color=viz.SERIES[0], opacity=0.35),
                                 hovertemplate="%{x:,.0f}: %{y:+.0f}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=viz.MUTED, width=1))
    fig.update_layout(**viz.plotly_layout(height=360, title=f"Вклад признака «{FEATURE_LABELS[feature]}» в цену, % "
                                                            "(каждая точка — объявление)"))
    fig.update_xaxes(title=FEATURE_LABELS[feature], tickformat=",.0f")
    fig.update_yaxes(title="Влияние на цену, %", ticksuffix="%")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Например, для возраста виден эффект амортизации: новые автомобили стоят заметно выше типичного, "
               "каждый год снижает цену, после ~20 лет кривая выходит на плато.")

with st.expander("Графики обучения (сохраняются также в MLflow)"):
    figs = card.get("figures", {})
    c1, c2 = st.columns(2)
    for i, key in enumerate(["pred_vs_actual", "errors", "shap_beeswarm", "comparison"]):
        path = config.ROOT / figs.get(key, "")
        if path.is_file():
            (c1 if i % 2 == 0 else c2).image(str(path))
    st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://localhost:5000", language="bash")
