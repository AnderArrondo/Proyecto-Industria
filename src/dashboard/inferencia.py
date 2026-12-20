import math
import os
from pathlib import Path

import httpx
import polars as pl
import streamlit as st

API = os.getenv("BENTOML_URL", "http://127.0.0.1:3000").rstrip("/")
DATA = Path(__file__).resolve().parents[2] / "data" / "data_original.parquet"
TARGETS = {
    "GT_compressor_decay": "Coeficiente de degradación del compresor",
    "GT_turbine_decay": "Coeficiente de degradación de la turbina",
}
LABELS = {
    "lp": "Posición de la palanca", "v": "Velocidad del buque",
    "GTT": "Par de la turbina", "GTn": "Revoluciones de la turbina",
    "GGn": "Revoluciones del generador", "Ts": "Par de estribor",
    "Tp": "Par de babor", "T48": "Temperatura de salida de la turbina",
    "T1": "Temperatura de entrada al compresor", "T2": "Temperatura de salida del compresor",
    "P48": "Presión de salida de la turbina", "P1": "Presión de entrada al compresor",
    "P2": "Presión de salida del compresor", "Pexh": "Presión de escape",
    "TIC": "Control de inyección", "mf": "Caudal de combustible",
}

def fetch_models():#preguntar a bento que modelos ya hay entrrnados
    try:
        response = httpx.post(f"{API}/list_models", json={}, timeout=15)
        response.raise_for_status()
        return response.json()
    except httpx.RequestError:
        st.error(f"No se pudo conectar con BentoML en {API}.")
        return []
    except httpx.HTTPStatusError as exc:
        st.error(f"Error al listar modelos (HTTP {exc.response.status_code}).")
        return []

def format_model(m):
    rmse = m.get("metrics", {}).get("rmse")
    rmse_txt = f" · RMSE {rmse:.5f}" if rmse is not None else ""
    return f"v{m['version']} · {m['algorithm']} · LP {m['lever_position']:g} · {m['target']}{rmse_txt}"


def activate_model(version: int):#cargar modelo
    try:
        response = httpx.post(f"{API}/load_model", json={"version": version}, timeout=30)
        response.raise_for_status()
        return True
    except (httpx.RequestError, httpx.HTTPStatusError) as exc:
        st.error(f"No se pudo cargar la versión v{version} en BentoML: {exc}")
        return False


def inputs(columns, example, group, model):
    values = {}
    for i, name in enumerate(columns):
        if i % 3 == 0:
            row = st.columns(3)
        values[name] = row[i % 3].number_input(
            f"{name} · {LABELS.get(name, name)}", value=float(example[name]),
            format="%.6f", step=0.001, key=f"{group}_{model}_{example['lp']}_{name}",
        )
    return values


def predict(values):
    try:
        with st.spinner("Calculando predicción…"):
            response = httpx.post(f"{API}/predict", json={"data": [values]}, timeout=30)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, list) or len(result) != 1:
                raise ValueError
            value = float(result[0])
            if not math.isfinite(value):
                raise ValueError
            return value
    except httpx.HTTPStatusError as exc:
        st.error(f"BentoML rechazó la petición (HTTP {exc.response.status_code}). "
                 "Comprueba que el modelo siga activo o vuelve a entrenarlo.")
    except httpx.RequestError:
        st.error(f"No se pudo obtener una respuesta de BentoML en {API}.")
    except (ValueError, TypeError):
        st.error("BentoML no devolvió una predicción numérica válida.")
    return None


st.title("Inferencia del modelo")
models=fetch_models()
if not models:
    st.info("No hay modelos entrenados todavía en MLflow.")
    st.page_link("dashboard/entrenamiento.py", label="Ir a entrenamiento", icon=":material/arrow_forward:")
    st.stop()

selected_model = st.selectbox(
    "Selecciona un modelo entrenado",
    options=models,
    format_func=format_model,
)

version = selected_model["version"]
if st.session_state.get("active_model_version") != version:
    with st.spinner(f"Cargando modelo v{version}…"):
        if activate_model(version):
            st.session_state.active_model_version = version

features = selected_model["features"]
lp = selected_model["lever_position"]
target = TARGETS.get(selected_model["target"], selected_model["target"])

df = pl.read_parquet(DATA).drop(list(TARGETS))
example = df.filter(pl.col("lp") == lp).row(0, named=True)
unused = [name for name in example if name not in features]

with st.container(border=True):
    model_col, target_col, lp_col = st.columns([1, 2, 1])
    model_col.caption("Modelo Seleccionado")
    model_col.write(selected_model["algorithm"])

    target_col.caption("Variable objetivo")
    target_col.write(target)
    lp_col.caption("Posición de entrenamiento")
    lp_col.write(f"LP {lp:g}")

with st.container(border=True):
    st.subheader(f"Variables del modelo: {len(features)}")
    values = inputs(features, example, "used", version)

if unused:
    with st.expander(f"Variables no utilizadas: {len(unused)}"):
        st.caption("Son opcionales. Puedes anotarlas aquí, pero no se enviarán al modelo ni afectarán al resultado.")
        inputs(unused, example, "unused", version)

if st.button("Calcular predicción", icon=":material/play_arrow:", type="primary", width="stretch"):
    prediction = predict(values)
    st.session_state.last_prediction = (version, lp, values, prediction)

previous = st.session_state.get("last_prediction")
if previous and previous[:3] == (version, lp, values) and previous[3] is not None:
    st.metric(target, f"{previous[3]:.6f}", border=True)
