from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import load_model
from src.train_model import FEATURE_COLUMNS, train_and_evaluate

DATASET_PATH = ROOT_DIR / "data" / "processed" / "acid_treatment_dataset.csv"
PRED_PATH = ROOT_DIR / "data" / "processed" / "test_predictions.csv"
META_PATH = ROOT_DIR / "models" / "metadata.json"
FI_PATH = ROOT_DIR / "models" / "feature_importance.csv"

TARGET_COL = "post_treatment_gain_percent"

COL_RU = {
    "wellbore_name": "Скважина",
    "npd_code": "Код NPD",
    "date": "Дата",
    "year": "Год",
    "month": "Месяц",
    "oil_m3_month": "Нефть, м3/мес",
    "gas_sm3_month": "Газ, ст.м3/мес",
    "water_m3_month": "Вода, м3/мес",
    "on_stream_days": "Работа, дней",
    "permeability_md": "Проницаемость, мД",
    "porosity_frac": "Пористость, доля",
    "skin_factor": "Скин-фактор",
    "reservoir_pressure_bar": "Пластовое давление, бар",
    "water_cut_percent": "Обводненность, %",
    "bottomhole_temp_c": "Забойная температура, C",
    "perforation_depth_m": "Глубина перфорации, м",
    "acid_type": "Тип кислоты",
    "acid_concentration_percent": "Концентрация кислоты, %",
    "acid_volume_m3": "Объем кислоты, м3",
    "injection_rate_m3h": "Расход закачки, м3/ч",
    "soak_time_h": "Время выдержки, ч",
    "pre_treatment_oil_rate_tpd": "Дебит до обработки, т/сут",
    "post_treatment_oil_rate_tpd": "Дебит после обработки, т/сут",
    "post_treatment_gain_percent": "Прирост после обработки, %",
    "actual": "Факт, %",
    "predicted": "Прогноз, %",
    "residual": "Остаток, %",
    "feature": "Признак",
    "importance": "Важность",
    "source_record": "Источник записи",
}

ACID_MAP_RU_TO_EN = {
    "Соляная (HCl)": "HCl",
    "Грязевая (HCl+HF)": "HCl_HF",
    "Органическая": "Organic",
    "Эмульгированная": "Emulsified",
}
ACID_MAP_EN_TO_RU = {v: k for k, v in ACID_MAP_RU_TO_EN.items()}


def feature_name_to_ru(name: str) -> str:
    if name.startswith("num__"):
        base = name.replace("num__", "", 1)
        return COL_RU.get(base, base)
    if name.startswith("cat__acid_type_"):
        acid = name.replace("cat__acid_type_", "", 1)
        return f"Тип кислоты: {ACID_MAP_EN_TO_RU.get(acid, acid)}"
    return COL_RU.get(name, name)


def _style() -> None:
    st.set_page_config(page_title="ML: Кислотная обработка", layout="wide")
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(120deg, #f4f7fb 0%, #dbe8f4 35%, #f6f9ff 100%);
                color: #0f172a !important;
            }
            .main-title {
                font-size: 2.1rem;
                font-weight: 800;
                color: #0c2d48;
                margin-bottom: 0.2rem;
            }
            .sub-title {
                color: #2a4d69;
                margin-top: 0;
                margin-bottom: 1rem;
            }
            .metric-card {
                background: #ffffff;
                padding: 0.7rem 1rem;
                border-radius: 0.8rem;
                border: 1px solid #dbe4ef;
            }
            .metric-card, .metric-card * {
                color: #102a43 !important;
            }
            [data-testid="stSidebar"] {
                background: #eaf1f8 !important;
            }
            [data-testid="stSidebar"] * {
                color: #102a43 !important;
            }
            .stTabs [data-baseweb="tab"] {
                color: #0f172a !important;
                font-weight: 600 !important;
            }
            .stMarkdown p, .stText, label {
                color: #0f172a !important;
            }
            [data-testid="stDataFrame"] div[role="gridcell"] {
                color: #0f172a !important;
                background-color: #ffffff !important;
            }
            [data-testid="stDataFrame"] div[role="columnheader"] {
                color: #0b2239 !important;
                background-color: #e9f0f7 !important;
                font-weight: 700 !important;
            }
            [data-testid="stDataFrame"] {
                border: 1px solid #c8d7e8 !important;
                border-radius: 10px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH, parse_dates=["date"])


@st.cache_data
def load_preds() -> pd.DataFrame:
    return pd.read_csv(PRED_PATH)


@st.cache_data
def load_metadata() -> dict:
    with META_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(FI_PATH)


def get_active_artifact() -> dict:
    if "session_model_artifact" in st.session_state:
        return st.session_state["session_model_artifact"]
    return load_model()


def get_active_predictions(default_pred: pd.DataFrame) -> pd.DataFrame:
    return st.session_state.get("session_pred_df", default_pred)


def get_active_importance(default_fi: pd.DataFrame) -> pd.DataFrame:
    return st.session_state.get("session_fi_df", default_fi)


def get_active_metrics(default_md: dict) -> dict:
    if "session_metrics" in st.session_state:
        m = st.session_state["session_metrics"]
        return {"r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"]}
    return default_md["metrics"]["random_forest_test"]


def _kpis(df: pd.DataFrame, metrics: dict, model_name: str) -> None:
    cols = st.columns(5)
    with cols[0]:
        st.markdown('<div class="metric-card">Строк<br><b>{:,}</b></div>'.format(len(df)), unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div class="metric-card">Модель<br><b>{}</b></div>'.format(model_name), unsafe_allow_html=True)
    with cols[2]:
        st.markdown('<div class="metric-card">R2<br><b>{:.3f}</b></div>'.format(metrics["r2"]), unsafe_allow_html=True)
    with cols[3]:
        st.markdown('<div class="metric-card">RMSE<br><b>{:.3f}</b></div>'.format(metrics["rmse"]), unsafe_allow_html=True)
    with cols[4]:
        st.markdown('<div class="metric-card">MAE<br><b>{:.3f}</b></div>'.format(metrics["mae"]), unsafe_allow_html=True)


def _plot_target_distribution(df: pd.DataFrame) -> None:
    st.markdown("**1) Распределение целевой переменной**: показывает, как часто встречаются разные значения прироста после обработки.")
    fig = px.histogram(
        df.sample(min(30000, len(df)), random_state=42),
        x=TARGET_COL,
        nbins=60,
        title="Распределение прироста после обработки",
        color_discrete_sequence=["#1f77b4"],
    )
    fig.update_layout(template="plotly_white", font=dict(color="#0f172a"))
    fig.update_xaxes(title="Прирост после обработки, %")
    fig.update_yaxes(title="Количество")
    st.plotly_chart(fig, use_container_width=True)


def _plot_acid_distribution(df: pd.DataFrame) -> None:
    st.markdown("**2) Распределение по типам кислоты**: показывает структуру датасета по видам применяемых кислот.")
    acid_df = df.sample(min(30000, len(df)), random_state=42).copy()
    acid_df["acid_type_ru"] = acid_df["acid_type"].map(ACID_MAP_EN_TO_RU).fillna(acid_df["acid_type"])
    fig = px.histogram(
        acid_df,
        x="acid_type_ru",
        title="Распределение по типам кислоты",
        color="acid_type_ru",
        color_discrete_sequence=["#195f9b", "#2d7db8", "#4c95c6", "#6aaad2"],
    )
    fig.update_layout(template="plotly_white", font=dict(color="#0f172a"), showlegend=False)
    fig.update_xaxes(title="Тип кислоты")
    fig.update_yaxes(title="Количество")
    st.plotly_chart(fig, use_container_width=True)


def _plot_corr(df: pd.DataFrame) -> None:
    st.markdown("**3) Корреляционная матрица**: показывает силу и направление линейной связи между ключевыми признаками.")
    numeric_cols = [
        "permeability_md",
        "porosity_frac",
        "skin_factor",
        "reservoir_pressure_bar",
        "water_cut_percent",
        "acid_concentration_percent",
        "acid_volume_m3",
        "injection_rate_m3h",
        "soak_time_h",
        "pre_treatment_oil_rate_tpd",
        TARGET_COL,
    ]
    corr = df[numeric_cols].corr()
    corr.columns = [COL_RU.get(c, c) for c in corr.columns]
    corr.index = [COL_RU.get(c, c) for c in corr.index]

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1.0,
        zmax=1.0,
        title="Корреляционная матрица признаков",
    )
    fig.update_layout(template="plotly_white", font=dict(color="#0f172a", size=13), height=980)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=12))
    fig.update_yaxes(tickfont=dict(size=12))
    st.plotly_chart(fig, use_container_width=True)


def _plot_actual_pred(pred_df: pd.DataFrame) -> None:
    st.markdown("**4) Факт vs прогноз**: показывает, насколько близко прогноз модели к реальным значениям.")
    sample_pred = pred_df.sample(min(25000, len(pred_df)), random_state=42)
    fig = px.scatter(
        sample_pred,
        x="actual",
        y="predicted",
        title="Факт vs прогноз",
        opacity=0.42,
        color_discrete_sequence=["#2a9d8f"],
    )
    fig.update_layout(template="plotly_white", font=dict(color="#0f172a"))
    fig.update_xaxes(title="Фактический прирост, %")
    fig.update_yaxes(title="Прогнозируемый прирост, %")
    st.plotly_chart(fig, use_container_width=True)


def _plot_residual(pred_df: pd.DataFrame) -> None:
    st.markdown("**5) График остатков**: показывает, есть ли систематическая ошибка модели на разных уровнях прогноза.")
    sample_pred = pred_df.sample(min(25000, len(pred_df)), random_state=42)
    fig = px.scatter(
        sample_pred,
        x="predicted",
        y="residual",
        title="График остатков",
        opacity=0.42,
        color_discrete_sequence=["#e76f51"],
    )
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    fig.update_layout(template="plotly_white", font=dict(color="#0f172a"))
    fig.update_xaxes(title="Прогноз, %")
    fig.update_yaxes(title="Остаток, %")
    st.plotly_chart(fig, use_container_width=True)


def _plot_feature_importance(fi_df: pd.DataFrame) -> None:
    st.markdown("**6) Топ-15 важнейших признаков**: показывает, какие параметры сильнее всего влияют на итоговый расчет.")
    top_fi = fi_df.head(15).sort_values("importance", ascending=True).copy()
    top_fi["feature_ru"] = top_fi["feature"].apply(feature_name_to_ru)
    top_fi["importance_label"] = top_fi["importance"].map(lambda v: f"{v:.3f}")
    colors = ["#1d4f91", "#3a7cb8"] + ["#89aecd"] * max(0, len(top_fi) - 2)
    top_fi["bar_color"] = colors[::-1]

    fig = px.bar(
        top_fi,
        x="importance",
        y="feature_ru",
        orientation="h",
        title="Топ-15 важнейших признаков (Random Forest)",
        text="importance_label",
        color="bar_color",
        color_discrete_map="identity",
    )
    fig.update_layout(template="plotly_white", font=dict(color="#0f172a"), height=760)
    fig.update_xaxes(title="Важность")
    fig.update_yaxes(title="")
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig, use_container_width=True)


def _scenario_tab(df: pd.DataFrame) -> None:
    st.markdown("### Сценарный расчет для одной скважины")
    st.info(
        "Расчет идет по текущей активной модели сессии. Если дообучение не выполнялось, используется базовая модель из `models/model.pkl`. "
        "Если дообучение выполнено, сценарий использует дообученную модель в рамках этой же сессии."
    )
    defaults = df.median(numeric_only=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        acid_type_ru = st.selectbox("Тип кислоты", options=list(ACID_MAP_RU_TO_EN.keys()), index=1)
        permeability_md = st.slider("Проницаемость, мД", 5.0, 2200.0, float(defaults["permeability_md"]), 1.0)
        porosity_frac = st.slider("Пористость, доля", 0.06, 0.34, float(defaults["porosity_frac"]), 0.005)
        skin_factor = st.slider("Скин-фактор", -4.5, 18.0, float(defaults["skin_factor"]), 0.1)
        reservoir_pressure_bar = st.slider("Пластовое давление, бар", 140.0, 420.0, float(defaults["reservoir_pressure_bar"]), 1.0)
    with c2:
        water_cut_percent = st.slider("Обводненность, %", 0.0, 99.5, float(defaults["water_cut_percent"]), 0.1)
        bottomhole_temp_c = st.slider("Забойная температура, C", 45.0, 165.0, float(defaults["bottomhole_temp_c"]), 0.5)
        perforation_depth_m = st.slider("Глубина перфорации, м", 1800.0, 4600.0, float(defaults["perforation_depth_m"]), 1.0)
        acid_concentration_percent = st.slider("Концентрация кислоты, %", 5.0, 21.0, float(defaults["acid_concentration_percent"]), 0.1)
    with c3:
        acid_volume_m3 = st.slider("Объем кислоты, м3", 6.0, 210.0, float(defaults["acid_volume_m3"]), 0.5)
        injection_rate_m3h = st.slider("Расход закачки, м3/ч", 0.6, 14.0, float(defaults["injection_rate_m3h"]), 0.1)
        soak_time_h = st.slider("Время выдержки, ч", 2.0, 48.0, float(defaults["soak_time_h"]), 0.5)
        pre_treatment_rate = st.slider("Дебит до обработки, т/сут", 0.1, 1200.0, float(defaults["pre_treatment_oil_rate_tpd"]), 0.5)

    payload = {
        "acid_type": ACID_MAP_RU_TO_EN[acid_type_ru],
        "permeability_md": permeability_md,
        "porosity_frac": porosity_frac,
        "skin_factor": skin_factor,
        "reservoir_pressure_bar": reservoir_pressure_bar,
        "water_cut_percent": water_cut_percent,
        "bottomhole_temp_c": bottomhole_temp_c,
        "perforation_depth_m": perforation_depth_m,
        "acid_concentration_percent": acid_concentration_percent,
        "acid_volume_m3": acid_volume_m3,
        "injection_rate_m3h": injection_rate_m3h,
        "soak_time_h": soak_time_h,
        "pre_treatment_oil_rate_tpd": pre_treatment_rate,
    }

    if st.button("Рассчитать прогноз"):
        artifact = get_active_artifact()
        X = pd.DataFrame([payload])[artifact["feature_columns"]]
        gain = float(artifact["pipeline"].predict(X)[0])
        post_rate = pre_treatment_rate * (1.0 + gain / 100.0)
        c1, c2 = st.columns(2)
        c1.metric("Прогноз прироста, %", f"{gain:.2f}")
        c2.metric("Оценка дебита после обработки, т/сут", f"{post_rate:.2f}")


def _retrain_tab(df: pd.DataFrame) -> None:
    st.markdown("### Дообучение модели на новом датасете")
    st.write(
        "Загрузите CSV с новыми наблюдениями. Дообучение выполняется в рамках текущей сессии и сразу влияет на вкладку `Сценарий`."
    )

    st.markdown("**Обязательные колонки CSV:**")
    st.code("\n".join(FEATURE_COLUMNS + [TARGET_COL]))

    st.markdown("**Формат данных:**")
    st.markdown(
        "- Числовые колонки в стандартном формате (точка как десятичный разделитель).\n"
        "- `acid_type`: одно из значений `HCl`, `HCl_HF`, `Organic`, `Emulsified` (можно и русские названия).\n"
        "- Целевая колонка `post_treatment_gain_percent` — фактический прирост после обработки, %."
    )

    template_row = {c: (0.0 if c != "acid_type" else "HCl_HF") for c in FEATURE_COLUMNS}
    template_row[TARGET_COL] = 10.0
    template_df = pd.DataFrame([template_row]).rename(columns=COL_RU)
    st.download_button(
        "Скачать шаблон CSV",
        data=template_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="template_new_data.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Загрузите новый CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        new_df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Не удалось прочитать CSV: {e}")
        return

    reverse_col = {v: k for k, v in COL_RU.items()}
    new_df = new_df.rename(columns=reverse_col)

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COL] if c not in new_df.columns]
    if missing:
        st.error(f"В загруженном файле отсутствуют обязательные колонки: {missing}")
        return

    new_df = new_df[FEATURE_COLUMNS + [TARGET_COL]].copy()
    acid_reverse = {k: v for k, v in ACID_MAP_RU_TO_EN.items()}
    new_df["acid_type"] = new_df["acid_type"].replace(acid_reverse)

    for c in FEATURE_COLUMNS:
        if c != "acid_type":
            new_df[c] = pd.to_numeric(new_df[c], errors="coerce")
    new_df[TARGET_COL] = pd.to_numeric(new_df[TARGET_COL], errors="coerce")
    new_df = new_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COL]).copy()

    st.success(f"Файл принят. Валидных строк: {len(new_df)}")
    st.dataframe(new_df.head(10).rename(columns=COL_RU), use_container_width=True, hide_index=True)

    use_full = st.checkbox("Использовать весь базовый датасет для дообучения", value=True)
    if use_full:
        base_train = df[FEATURE_COLUMNS + [TARGET_COL]].copy()
    else:
        sample_n = st.slider("Размер базовой выборки для ускорения", min_value=10000, max_value=min(60000, len(df)), value=30000, step=5000)
        base_train = df[FEATURE_COLUMNS + [TARGET_COL]].sample(sample_n, random_state=42).copy()

    if st.button("Дообучить модель в текущей сессии", type="primary"):
        with st.spinner("Идет дообучение модели..."):
            combined = pd.concat([base_train, new_df], ignore_index=True)
            result = train_and_evaluate(combined, target_col=TARGET_COL, random_state=42)

        st.session_state["session_model_artifact"] = {
            "model_type": "RandomForestRegressor (дообученная, сессия)",
            "pipeline": result["rf_pipeline"],
            "feature_columns": result["feature_columns"],
            "target_column": TARGET_COL,
        }
        st.session_state["session_pred_df"] = result["predictions"]
        st.session_state["session_fi_df"] = result["feature_importance"]
        st.session_state["session_metrics"] = result["rf_metrics"]
        st.session_state["session_rows"] = len(combined)

        st.success("Дообучение завершено. Вкладка `Сценарий` теперь использует новую модель этой сессии.")
        st.write("Метрики дообученной модели:", result["rf_metrics"])


def main() -> None:
    _style()
    st.markdown('<p class="main-title">ML-дашборд по кислотной обработке</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Модель RandomForestRegressor для прогноза прироста дебита на реальных + синтетических данных.</p>',
        unsafe_allow_html=True,
    )

    missing = [p for p in [DATASET_PATH, PRED_PATH, META_PATH, FI_PATH] if not p.exists()]
    if missing:
        st.error("Не найдены артефакты проекта. Сначала запустите подготовку данных и обучение.")
        st.code("python PS/src/data_pipeline.py\npython PS/src/train_model.py")
        st.stop()

    _ = get_active_artifact()
    df = load_dataset()
    pred_df = get_active_predictions(load_preds())
    metadata = load_metadata()
    fi_df = get_active_importance(load_feature_importance())

    with st.sidebar:
        st.header("Источник данных")
        st.markdown(
            "- Публичные данные месторождения Volve\n"
            "- Источник: https://github.com/f0nzie/volve-reservoir-model-evolution\n"
            "- Сырой файл: production_history_raw.CSV"
        )
        st.markdown("---")
        st.caption("Целевая переменная модели: прирост после обработки, % (`post_treatment_gain_percent`)")
        if "session_model_artifact" in st.session_state:
            st.success("Активна дообученная модель (текущая сессия)")

    active_metrics = get_active_metrics(metadata)
    active_model_name = (
        st.session_state["session_model_artifact"]["model_type"]
        if "session_model_artifact" in st.session_state
        else metadata["model_type"]
    )
    display_df = df if "session_rows" not in st.session_state else df.head(st.session_state["session_rows"])
    _kpis(display_df, active_metrics, active_model_name)

    tab1, tab2, tab3, tab4 = st.tabs(["Обзор", "Аналитика", "Сценарий", "Дообучение"])

    with tab1:
        st.write(
            "Проект прогнозирует процентный прирост добычи после кислотной обработки. "
            "Модель обучена на большом наборе данных, построенном на основе реальной производственной базы "
            "и синтетического расширения в инженерно допустимых диапазонах."
        )

        with st.expander("Как обучалась модель и почему выбран RandomForestRegressor", expanded=True):
            st.markdown(
                """
1. **Цель модели**: предсказать `post_treatment_gain_percent` (прирост дебита после обработки, %).
2. **Данные**: базовые реальные производственные данные + синтетическое расширение до большого объема выборки.
3. **Признаки**: параметры пласта, режима закачки, состава кислоты и исходного дебита.
4. **Как работает RandomForestRegressor**: строится много деревьев решений на случайных подвыборках данных и признаков; итоговый прогноз — среднее по всем деревьям.
5. **Почему выбран этот тип модели**: устойчив к шуму и выбросам, хорошо ловит нелинейные зависимости.
6. **Проверка качества**: holdout-тест + кросс-валидация, метрики `R2`, `RMSE`, `MAE`.
7. **Что значат метрики**:
   - `R2`: доля объясненной моделью вариации (чем ближе к 1, тем лучше).
   - `RMSE`: среднеквадратичная ошибка в единицах целевой переменной (сильнее штрафует крупные ошибки).
   - `MAE`: средняя абсолютная ошибка (насколько в среднем прогноз отклоняется от факта).
8. **Что такое GradientBoostingRegressor**: бустинговая модель, где деревья обучаются последовательно, исправляя ошибки предыдущих; в проекте используется как бенчмарк.
"""
            )

        with st.expander("Запуск проекта", expanded=False):
            st.markdown(
                """
Проект переносимый: достаточно скопировать папку `PS` целиком.

**Windows (PowerShell):**
1. `cd <путь>\\PS`
2. `powershell -ExecutionPolicy Bypass -File .\\start.ps1`

Скрипт сам создаст окружение `PS\\.venv_ps`, установит зависимости, проверит данные/модель и запустит дашборд.
"""
            )

        show_df = df.head(20).rename(columns=COL_RU)
        if "Тип кислоты" in show_df.columns:
            show_df["Тип кислоты"] = show_df["Тип кислоты"].map(ACID_MAP_EN_TO_RU).fillna(show_df["Тип кислоты"])
        if "Источник записи" in show_df.columns:
            show_df["Источник записи"] = show_df["Источник записи"].replace(
                {"real_enhanced": "Реальные (обогащенные)", "synthetic": "Синтетические"}
            )

        st.dataframe(
            show_df.style.set_properties(**{"background-color": "#ffffff", "color": "#102a43", "font-size": "14px"}),
            use_container_width=True,
            hide_index=True,
        )

    with tab2:
        _plot_target_distribution(df)
        _plot_acid_distribution(df)
        _plot_corr(df)
        _plot_actual_pred(pred_df)
        _plot_residual(pred_df)
        _plot_feature_importance(fi_df)

    with tab3:
        _scenario_tab(df)

    with tab4:
        _retrain_tab(df)


if __name__ == "__main__":
    main()
