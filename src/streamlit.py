import streamlit as st
import polars as pl
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error

st.title("Información del Dataset")


#DATOS
path_data=Path("./data")

@st.cache_data #asi en cada click no se carga el df entero, solo al principio
def cargar_datos():
    return pl.read_parquet(path_data / "data.parquet")

df = cargar_datos()
#COMNFIGURACION GLOBAL
st.set_page_config(
    page_title="Dashboard Degradación de Fragata",
    page_icon="📊",
    layout="wide",                  # Usa todo el ancho de la pantalla
    initial_sidebar_state="expanded" # Sidebar abierta por defecto
)

plt.rcParams.update({
    "figure.figsize": (10, 4),
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "axes.spines.top": False,       # Quita el borde superior del gráfico
    "axes.spines.right": False,     # Quita el borde derecho (look más limpio)
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

st.markdown("""
<style>
    /* Quita el borde exterior de la caja */
    div[data-testid="stExpander"] details {
        border: none !important;
        box-shadow: none !important;
        background-color: transparent !important;
    }
    /* Quita el fondo al pasar el ratón por el título */
    div[data-testid="stExpander"] summary:hover {
        background-color: transparent !important;
    }
    /* Opcional: hace que el título del expander se vea tamaño subheader */
    div[data-testid="stExpander"] summary p {
        font-size: 1.5rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)
#MODELOS
@st.cache_resource
def entrenar_rf(df_in, feature_cols, target):
    X_train, X_test, y_train, y_test = train_test_split(
        df_in.select(feature_cols).to_numpy(),
        df_in.select(target).to_numpy().ravel(),
        test_size=0.2,
        random_state=42,
    )
    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_predictions = rf.predict(X_test)

    #metricas
    r2=r2_score(y_test,rf_predictions)
    mae = mean_absolute_error(y_test, rf_predictions)
    rmse = root_mean_squared_error(y_test, rf_predictions)

    return rf, r2, mae, rmse

@st.cache_resource
def entrenar_gb(df_in, feature_cols, target):
    X_train, X_test, y_train, y_test = train_test_split(
        df_in.select(feature_cols).to_numpy(),
        df_in.select(target).to_numpy().ravel(),
        test_size=0.2,
        random_state=42,
    )
    gb = GradientBoostingRegressor(n_estimators=300, random_state=42)
    gb.fit(X_train, y_train)
    gb_predictions = gb.predict(X_test)

    #metricas
    r2=r2_score(y_test,gb_predictions)
    mae = mean_absolute_error(y_test, gb_predictions)
    rmse = root_mean_squared_error(y_test, gb_predictions)

    return gb, r2, mae, rmse


with st.sidebar:
    st.header("Filtros")
    
    columnas_elegida = st.multiselect(
        "Selecciona una columna", 
        options=df.columns,
        default=df.columns
    )
    
    # Filtro rápido de número de filas a mostrar
    max_filas = min(1000, len(df))
    num_filas = st.slider(
        "Filas a mostrar", 
        min_value=10, 
        max_value=max_filas, 
        value=min(10, max_filas)
    )
    df_filtrado = df[columnas_elegida][:num_filas]


with st.expander("Visualización del Dataframe", expanded=False):
    st.dataframe(df_filtrado, use_container_width=True)
    


# Ejemplo rápido de filtro
with st.expander("Visualización de filas específicas", expanded=True):
    cols = [c for c in df.columns if c not in ["v","GT_compressor_decay","GT_turbine_decay"]]
    filas_seleccionadas = st.multiselect("Seleccionar Filas",cols)
    target_col=st.selectbox("Target",["v","GT_compressor_decay","GT_turbine_decay"])
    # df_filtrado = df[filas_seleccionadas]

    df_velocidad=df[filas_seleccionadas+[target_col]]
    # fila_velocidad=df["v"]
    # df_velocidad["v"]=fila_velocidad
    df_velocidad = df_velocidad.sort(target_col)

    for fila in filas_seleccionadas:
        fig, ax = plt.subplots(figsize=(10, 4))
        
        ax.plot(df_velocidad[target_col], df_velocidad[fila], color="#1f77b4", linewidth=2, label=target_col)

        # Estilo básico
        ax.set_title(f"{fila} vs {target_col}")
        ax.set_xlabel(f"{target_col}")
        ax.set_ylabel(fila)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Rotar etiquetas del eje X (muy útil si son fechas o texto)
        plt.xticks(rotation=45)
        plt.tight_layout()

        st.pyplot(fig)

        # Cerrar la figura para evitar que se acumulen en memoria
        plt.close(fig)


with st.expander("Desarrollo de Predictores", expanded=True):
    target_col=st.selectbox("Variable Objetivo", ["GT_compressor_decay","GT_turbine_decay"])
    mostrar_plots=st.checkbox("Mostrar Plots")

    X_train, X_test, y_train, y_test = train_test_split(
        df[cols],
        df[target_col],
        test_size=0.2,      # 20% para prueba, 80% para entrenamiento
        random_state=42,    # semilla para que el reparto sea reproducible
    )

    st.subheader("Random Forest Regressor")
    with st.spinner("Entrenando Random Forest"):
        rf, rf_r2, rf_mae, rf_rmse  = entrenar_rf(df, cols, target_col)
    
    m1_rf, m2_rf, m3_rf = st.columns(3)
    m1_rf.metric("R²", f"{rf_r2:.4f}")
    m2_rf.metric("MAE", f"{rf_mae:.5f}")
    m3_rf.metric("RMSE", f"{rf_rmse:.5f}")


    st.subheader("Gradient Boosting Regressor")
    with st.spinner("Entrenando Gradient Boosting"):
        gb, gb_r2, gb_mae, gb_rmse  = entrenar_gb(df, cols, target_col)
        
        m1_gb, m2_gb, m3_gb = st.columns(3)
        m1_gb.metric("R²", f"{gb_r2:.4f}")
        m2_gb.metric("MAE", f"{gb_mae:.5f}")
        m3_gb.metric("RMSE", f"{gb_rmse:.5f}")



