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


def inputs(columns, example, group):
    values = {}
    for i, name in enumerate(columns):
        if i % 3 == 0:
            row = st.columns(3)
        values[name] = row[i % 3].number_input(
            f"{name} · {LABELS.get(name, name)}", value=float(example[name]),
            format="%.6f", step=0.001, key=f"{group}_{example['lp']}_{name}",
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
training = st.session_state.get("last_training")
if not training:
    st.info("Entrena un modelo en esta sesión para configurar las entradas de la predicción.")
    st.page_link("dashboard/entrenamiento.py", label="Ir a entrenamiento", icon=":material/arrow_forward:")
    st.stop()

config, metadata = training
features = metadata["features"]
lp = config["lever_position"]
target = TARGETS[metadata["target"]]
df = pl.read_parquet(DATA).drop(list(TARGETS))
example = df.filter(pl.col("lp") == lp).row(0, named=True)
unused = [name for name in example if name not in features]

with st.container(border=True):
    model_col, target_col, lp_col = st.columns([1, 2, 1])
    model_col.caption("Último modelo de esta sesión")
    model_col.write(metadata["algorithm"])
    target_col.caption("Variable objetivo")
    target_col.write(target)
    lp_col.caption("Posición de entrenamiento")
    lp_col.write(f"LP {lp:g}")

with st.container(border=True):
    st.subheader(f"Variables del modelo: {len(features)}")
    values = inputs(features, example, "used")

if unused:
    with st.expander(f"Variables no utilizadas: {len(unused)}"):
        st.caption("Son opcionales. Puedes anotarlas aquí, pero no se enviarán al modelo ni afectarán al resultado.")
        inputs(unused, example, "unused")

if st.button("Calcular predicción", icon=":material/play_arrow:", type="primary", width="stretch"):
    prediction = predict(values)
    st.session_state.last_prediction = (metadata, lp, values, prediction)

previous = st.session_state.get("last_prediction")
if previous and previous[:3] == (metadata, lp, values) and previous[3] is not None:
    st.metric(target, f"{previous[3]:.6f}", border=True)
