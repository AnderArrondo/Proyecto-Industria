from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import polars as pl
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("./data")
TARGETS = ["GT_compressor_decay", "GT_turbine_decay"]
VARIABLE_DESCRIPTIONS = [
    {"Variable": "lp", "Descripción": "Posición de la palanca de mando", "Unidad": "-"},
    {"Variable": "v", "Descripción": "Velocidad del buque (convertida de nudos a km/h)", "Unidad": "km/h"},
    {"Variable": "GTT", "Descripción": "Par del eje de la turbina de gas (GT shaft torque)", "Unidad": "kN·m"},
    {"Variable": "GTn", "Descripción": "Revoluciones de la turbina de gas", "Unidad": "rpm"},
    {"Variable": "GGn", "Descripción": "Revoluciones del generador de gas", "Unidad": "rpm"},
    {"Variable": "Ts", "Descripción": "Par de la hélice de estribor", "Unidad": "kN"},
    {"Variable": "Tp", "Descripción": "Par de la hélice de babor", "Unidad": "kN"},
    {"Variable": "T48", "Descripción": "Temperatura de salida de la turbina de alta presión", "Unidad": "°C"},
    {"Variable": "T1", "Descripción": "Temperatura de entrada del aire al compresor", "Unidad": "°C"},
    {"Variable": "T2", "Descripción": "Temperatura de salida del aire del compresor", "Unidad": "°C"},
    {"Variable": "P48", "Descripción": "Presión de salida de la turbina de alta presión", "Unidad": "bar"},
    {"Variable": "P1", "Descripción": "Presión de entrada del aire al compresor", "Unidad": "bar"},
    {"Variable": "P2", "Descripción": "Presión de salida del aire del compresor", "Unidad": "bar"},
    {"Variable": "Pexh", "Descripción": "Presión de los gases de escape de la turbina", "Unidad": "bar"},
    {"Variable": "TIC", "Descripción": "Control de inyección de la turbina", "Unidad": "%"},
    {"Variable": "mf", "Descripción": "Caudal de combustible", "Unidad": "kg/s"},
    {"Variable": "GT_compressor_decay", "Descripción": "Coeficiente de degradación del compresor (kMc)", "Unidad": "-"},
    {"Variable": "GT_turbine_decay", "Descripción": "Coeficiente de degradación de la turbina (kMt)", "Unidad": "-"},
]


@st.cache_data
def load_data():
    return pl.read_parquet(DATA_PATH / "data.parquet").with_columns((pl.col("v") * 1.852).alias("v"))


def configure_plots():
    plt.rcParams.update({
        "figure.figsize": (10, 4),
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def build_sidebar(df):
    with st.sidebar:
        st.header("Filtros")
        selected_columns = st.multiselect(
            "Selecciona una columna",
            options=df.columns,
            default=df.columns,
        )
        max_rows = min(1000, len(df))
        num_rows = st.slider(
            "Filas a mostrar",
            min_value=10,
            max_value=max_rows,
            value=min(10, max_rows),
        )
        return df[selected_columns][:num_rows]


def feature_columns(df):
    return [column for column in df.columns if column not in ["v", *TARGETS]]


def dimension_columns(df):
    return [column for column in df.columns if column not in [*TARGETS, "lp", "v"]]


def regression_metrics(y_true, y_pred):
    return (
        r2_score(y_true, y_pred),
        mean_absolute_error(y_true, y_pred),
        root_mean_squared_error(y_true, y_pred),
    )


@st.cache_resource
def train_random_forest(df, columns, target):
    x_train, x_test, y_train, y_test = train_test_split(
        df.select(columns).to_numpy(),
        df.select(target).to_numpy().ravel(),
        test_size=0.2,
        random_state=42,
    )
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    r2, mae, rmse = regression_metrics(y_test, model.predict(x_test))
    return model, r2, mae, rmse


@st.cache_resource
def train_gradient_boosting(df, columns, target):
    x_train, x_test, y_train, y_test = train_test_split(
        df.select(columns).to_numpy(),
        df.select(target).to_numpy().ravel(),
        test_size=0.2,
        random_state=42,
    )
    model = GradientBoostingRegressor(n_estimators=300, random_state=42)
    model.fit(x_train, y_train)
    r2, mae, rmse = regression_metrics(y_test, model.predict(x_test))
    return model, r2, mae, rmse


def render_general(tab, df_filtered):
    with tab:
        st.dataframe(df_filtered, use_container_width=True)
        st.subheader("Descripción de variables")
        st.table(VARIABLE_DESCRIPTIONS)


def plot_correlation_heatmap(data_lp, title):
    values = data_lp.to_numpy().astype(float)
    columns = list(data_lp.columns)
    constant_columns = [column for i, column in enumerate(columns) if np.std(values[:, i]) <= 1e-8]
    correlation = np.nan_to_num(np.corrcoef(values, rowvar=False), nan=0.0)

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(image, ax=ax)
    ax.grid(False)
    ax.set_title(f"Matriz de correlación - {title}")
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(columns)))
    ax.set_yticklabels(columns, fontsize=7)

    for i in range(len(columns)):
        for j in range(len(columns)):
            text = "n/d" if columns[i] in constant_columns or columns[j] in constant_columns else f"{correlation[i, j]:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=5)

    st.pyplot(fig)
    plt.close(fig)


def plot_feature_against_targets(data_lp, feature, level):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    y = data_lp[feature].to_numpy().astype(float)

    for ax, target in zip(axes, TARGETS):
        x = data_lp[target].to_numpy().astype(float)
        ax.scatter(x, y, color="red", s=10, alpha=0.9)

        if np.std(x) > 1e-8:
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, color="blue", linewidth=2)

        ax.set_title(f"{feature} vs {target} (lp = {level:g})")
        ax.set_xlabel(f"{target} (lp = {level:g})")
        ax.set_ylabel(f"{feature} (lp = {level:g})")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_correlations(tab, df):
    with tab:
        columns = feature_columns(df)
        levels = np.sort(df["lp"].unique().to_numpy())
        selected_features = st.multiselect("Seleccionar Filas", columns)

        for level, level_tab in zip(levels, st.tabs([f"lp = {value:g}" for value in levels])):
            with level_tab:
                data_lp = df.filter(pl.col("lp") == level)
                st.subheader(f"Matriz de correlación (lp = {level:g})")
                plot_correlation_heatmap(data_lp, f"lp = {level:g}")

                for feature in selected_features:
                    plot_feature_against_targets(data_lp, feature, level)


@st.cache_data
def load_level_data(df, columns, level):
    level_data = df.filter(pl.col("lp") == level)
    sample = level_data.sample(n=min(300, len(level_data)), seed=42)
    raw_values = sample.select(columns).to_numpy().astype(float)
    scaled_values = StandardScaler().fit_transform(raw_values[:, raw_values.std(axis=0) > 1e-8])
    target_values = {target: sample[target].to_numpy() for target in TARGETS}
    return scaled_values, target_values


@st.cache_data
def compute_pca(values):
    pca = PCA().fit(values)
    return pca.transform(values)[:, :3], pca.explained_variance_ratio_


def render_pca_column(container, pca_values, target_values, target, variance, level):
    fig = px.scatter_3d(
        x=pca_values[:, 0],
        y=pca_values[:, 1],
        z=pca_values[:, 2],
        color=target_values,
        color_continuous_scale="Viridis",
        opacity=0.5,
        labels={
            "x": f"PC1 ({variance[0] * 100:.1f}%)",
            "y": f"PC2 ({variance[1] * 100:.1f}%)",
            "z": f"PC3 ({variance[2] * 100:.1f}%)",
            "color": target,
        },
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(
        title=f"PCA - {target} (lp = {level:g})",
        height=500,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    container.plotly_chart(fig, use_container_width=True, key=f"pca_{target}")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(1, len(variance) + 1), variance * 100)
    ax.set_title(f"Varianza explicada - {target} (lp = {level:g})")
    ax.set_xlabel("Componente principal")
    ax.set_ylabel("Varianza explicada (%)")
    ax.set_xticks(range(1, len(variance) + 1))
    container.pyplot(fig)
    plt.close(fig)


def render_dimension_reduction(tab, df):
    with tab:
        columns = dimension_columns(df)
        levels = np.sort(df["lp"].unique().to_numpy())
        level = st.radio("Selecciona lp", levels, format_func=lambda value: f"lp = {value:g}", horizontal=True)
        values, target_values = load_level_data(df, columns, level)
        pca_values, variance = compute_pca(values)
        left_column, right_column = st.columns(2)

        for container, (target, target_array) in zip([left_column, right_column], target_values.items()):
            render_pca_column(container, pca_values, target_array, target, variance, level)


def show_model_metrics(r2, mae, rmse):
    first, second, third = st.columns(3)
    first.metric("R²", f"{r2:.4f}")
    second.metric("MAE", f"{mae:.5f}")
    third.metric("RMSE", f"{rmse:.5f}")


def render_predictors(tab, df):
    with tab:
        columns = feature_columns(df)
        target = st.selectbox("Variable Objetivo", TARGETS)
        st.checkbox("Mostrar Plots")

        st.subheader("Random Forest Regressor")
        with st.spinner("Entrenando Random Forest"):
            _, r2, mae, rmse = train_random_forest(df, columns, target)
        show_model_metrics(r2, mae, rmse)

        st.subheader("Gradient Boosting Regressor")
        with st.spinner("Entrenando Gradient Boosting"):
            _, r2, mae, rmse = train_gradient_boosting(df, columns, target)
            show_model_metrics(r2, mae, rmse)


def main():
    st.set_page_config(
        page_title="Dashboard Degradación de Fragata",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    configure_plots()
    df = load_data()
    st.title("Información del Dataset")
    df_filtered = build_sidebar(df)

    general_tab, correlations_tab, dimension_tab, predictors_tab = st.tabs(
        ["General", "Correlaciones", "Dim. Red.", "Predictores"]
    )
    render_general(general_tab, df_filtered)
    render_correlations(correlations_tab, df)
    render_dimension_reduction(dimension_tab, df)
    render_predictors(predictors_tab, df)


main()
