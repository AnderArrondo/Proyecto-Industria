import json
import os
from pathlib import Path

import httpx
import polars as pl
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

API = os.getenv("BENTOML_URL", "http://127.0.0.1:3000").rstrip("/")
DATA = Path(__file__).resolve().parents[2] / "data" / "data.parquet"
MODELS = {
    "RandomForest": ("Random Forest", RandomForestRegressor),
    "LinearRegression": ("Regresión lineal", LinearRegression),
    "GradientBoosting": ("Gradient Boosting", GradientBoostingRegressor),
    "MLP": ("Red neuronal · MLP", MLPRegressor),
}
TARGETS = {"GT_compressor_decay": "Degradación del compresor",
           "GT_turbine_decay": "Degradación de la turbina"}
METRICS = {"r2": "R²", "mae": "MAE", "rmse": "RMSE"}


@st.cache_data
def dataset_options(modified):
    df = pl.read_parquet(DATA)
    excluded = {"T1", "v", "P1", "Pexh", "lp", *TARGETS}
    counts = df.group_by("lp").len().sort("lp")
    return dict(counts.iter_rows()), [c for c in df.columns if c not in excluded]


def change_layers(delta):
    st.session_state.layer_count += delta


def architecture():
    st.markdown("**Capas ocultas**")
    st.session_state.setdefault("layer_count", 1)
    add, remove = st.columns(2)
    add.button("Añadir capa", icon=":material/add:", width="stretch",
               on_click=change_layers, args=(1,))
    remove.button("Quitar última", icon=":material/remove:", width="stretch",
                  disabled=st.session_state.layer_count == 1, on_click=change_layers, args=(-1,))
    layers = []
    for i in range(st.session_state.layer_count):
        if i % 3 == 0:
            row = st.columns(3)
        layers.append(row[i % 3].number_input(
            f"Neuronas · capa {i + 1}", 1, 4096, 100 if i == 0 else 32, key=f"layer_{i}"
        ))
    return layers


def parameters(algorithm):
    p = {}
    if algorithm == "LinearRegression":
        p["fit_intercept"] = st.toggle("Ajustar término independiente", True)
        p["positive"] = st.toggle("Solo coeficientes positivos")
    elif algorithm == "MLP":
        p["hidden_layer_sizes"] = architecture()
        a, b = st.columns(2)
        p["activation"] = a.selectbox("Activación", ["relu", "tanh", "logistic", "identity"])
        p["solver"] = b.selectbox("Optimizador", ["adam", "sgd", "lbfgs"])
        p["max_iter"] = a.number_input("Iteraciones máximas", 1, value=200)
        if p["solver"] != "lbfgs":
            p["learning_rate_init"] = b.number_input(
                "Tasa de aprendizaje inicial", 0.000001, value=0.001, step=0.0001, format="%.6f"
            )
            if p["solver"] == "sgd":
                p["learning_rate"] = st.selectbox(
                    "Estrategia de aprendizaje (learning_rate)",
                    ["constant", "invscaling", "adaptive"],
                    help="Mantiene la tasa, la reduce con el tiempo o la ajusta si deja de mejorar.",
                )
            p["early_stopping"] = st.toggle("Parada temprana")
    else:
        forest = algorithm == "RandomForest"
        a, b = st.columns(2)
        p["n_estimators"] = a.number_input("Árboles", 1, value=100, key=f"trees_{algorithm}")
        p["max_depth"] = b.number_input(
            "Profundidad máxima", 1, value=None if forest else 3,
            placeholder="Sin límite", key=f"depth_{algorithm}"
        )
        p["min_samples_leaf"] = a.number_input("Muestras por hoja", 1, value=1)
        p["min_samples_split"] = b.number_input("Muestras para dividir", 2, value=2)
        if forest:
            p["bootstrap"] = st.toggle("Muestreo con reemplazo", True)
        else:
            p["learning_rate"] = a.number_input(
                "Tasa de aprendizaje", 0.0001, value=0.1, step=0.01, format="%.4f"
            )
            p["subsample"] = b.slider("Fracción por árbol", 0.01, 1.0, 1.0)

    with st.expander("Hiperparámetros avanzados"):
        defaults = MODELS[algorithm][1]().get_params()
        if algorithm == "MLP":
            # La estrategia solo se aplica a SGD. L-BFGS tampoco usa tasa inicial.
            defaults.pop("learning_rate")
            defaults.pop("learning_rate_init")
        available = sorted(defaults.keys() - p.keys())
        st.caption("Parámetros adicionales del modelo: " + ", ".join(available))
        raw = st.text_area("Opciones adicionales en JSON", placeholder="{}",
                           key=f"advanced_{algorithm}", height=90)
        try:
            extra = json.loads(raw.strip() or "{}")
            if not isinstance(extra, dict) or not extra.keys() <= set(available):
                raise ValueError
            json.dumps(extra, allow_nan=False)
            p.update(extra)
        except ValueError:
            return None
    return p


def train(payload):
    try:
        with st.spinner("Entrenando y evaluando el modelo…"):
            response = httpx.post(f"{API}/train", json=payload, timeout=600)
            response.raise_for_status()
            result = response.json()
            if (not isinstance(result, dict)
                    or not isinstance(result.get("metrics"), dict)
                    or not METRICS.keys() <= result["metrics"].keys()
                    or not isinstance(result.get("training"), dict)
                    or not {"validation_samples", "training_time_seconds"} <= result["training"].keys()
                    or "hyperparameters" not in result):
                raise ValueError
            st.session_state.last_training = (payload, result)
    except httpx.TimeoutException:
        st.error("Se agotó el tiempo de espera. Comprueba el servidor antes de repetir el entrenamiento.")
    except httpx.HTTPStatusError as exc:
        st.error(f"BentoML devolvió un error {exc.response.status_code}. Revisa la configuración.")
        st.code(exc.response.text[:500])
    except httpx.RequestError:
        st.error(f"No se pudo conectar con BentoML en {API}. Comprueba que el servicio está activo.")
    except ValueError:
        st.error("La respuesta del servidor no contiene las métricas esperadas.")


def results(current):
    previous = st.session_state.get("last_training")
    if not previous:
        return
    config, result = previous
    st.divider()
    st.subheader("Última evaluación")
    if config != current:
        st.info("Estos resultados corresponden a una configuración anterior.")
    info = result["training"]
    st.caption(f"{MODELS[config['algorithm']][0]} · {TARGETS[config['target']]} · "
               f"LP {config['lever_position']:g} · {info['validation_samples']} muestras de validación")
    columns = st.columns(4)
    for col, (key, label) in zip(columns, METRICS.items()):
        col.metric(label, f"{result['metrics'][key]:.6g}", border=True)
    columns[3].metric("Tiempo de entrenamiento", f"{info['training_time_seconds']:.2f} s", border=True)
    cv = result.get("cv_metrics")
    if cv:
        st.markdown(f"**Validación cruzada · {info['cv_folds']} particiones**")
        for col, (key, label) in zip(st.columns(3), METRICS.items()):
            col.metric(f"{label} medio", f"{cv[key]['mean']:.6g}")
            col.caption(f"Desviación estándar · {cv[key]['std']:.4g}")
        with st.expander("Resultados por partición"):
            st.dataframe({"Partición": list(range(1, info["cv_folds"] + 1)),
                          **{label: cv[k]["folds"] for k, label in METRICS.items()}}, hide_index=True)
    with st.expander("Configuración del modelo evaluado"):
        st.json({**config, "hyperparameters": result["hyperparameters"]})


st.title("Entrenamiento y evaluación de modelos")
counts, variables = dataset_options(DATA.stat().st_mtime_ns)
with st.container(border=True):
    a, b, c = st.columns([1, 1.25, 1])
    algorithm = a.selectbox("Algoritmo", list(MODELS), format_func=lambda k: MODELS[k][0])
    target = b.selectbox("Variable objetivo", list(TARGETS), format_func=TARGETS.get)
    lp = c.selectbox("Posición de la palanca (lp)", list(counts), format_func=lambda x: f"{x:g}")

left, right = st.columns(2)
with left.container(border=True):
    st.subheader("Datos y validación")
    features = st.multiselect("Variables de entrada", variables, default=variables,
                              help="La posición lp es constante dentro del grupo seleccionado.")
    percent = st.slider("Datos de entrenamiento", 1, 99, 80, format="%d %%")
    n = int(counts[lp] * (percent / 100))
    st.caption(f"{n} para entrenamiento · {counts[lp] - n} para validación final")
    shuffle = st.toggle("Mezclar observaciones", True)
    cv = st.toggle("Validación cruzada", help="Solo se divide el conjunto de entrenamiento.")
    folds = st.number_input("Particiones (K-Fold)", 2, n // 2, min(5, n // 2), disabled=not cv)
with right.container(border=True):
    st.subheader("Hiperparámetros")
    params = parameters(algorithm)

payload = dict(algorithm=algorithm, target=target, lever_position=lp, features=features,
               hyperparameters=params, custom=dict(train_split=percent / 100, shuffle=shuffle,
                                                   cross_validation=cv, cv_folds=folds))
if params is None:
    st.warning("Introduce un objeto JSON válido con las claves del apartado avanzado.")
if not features:
    st.warning("Selecciona al menos una variable de entrada.")
if st.button("Entrenar modelo", type="primary", icon=":material/play_arrow:",
             width="stretch", disabled=not features or params is None):
    train(payload)
results(payload)
