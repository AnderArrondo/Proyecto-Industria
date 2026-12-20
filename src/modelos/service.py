import bentoml
from bentoml.exceptions import InvalidArgument

from src.modelos.modelo import BaseModel

import pandas as pd

import mlflow
import mlflow.sklearn
import os
import json

DATA_PATH = 'data/data_original.parquet'

def load_data(path):
    return pd.read_parquet(path)


#MLFLOW
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "decay_coefficient_experiment"
REGISTERED_MODEL_NAME = "decay_coefficient_model"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


@bentoml.service(workers=1)
class DecayCoefficientService:

    def __init__(self):
        self.data = load_data(DATA_PATH)
        self.model = None
        self.features = None
        self._load_latest_model()


    def _load_latest_model(self):
        """Intenta cargar la última versión registrada en MLflow al arrancar."""
        client = mlflow.tracking.MlflowClient()
        try:
            versions = client.search_model_versions(
                f"name='{REGISTERED_MODEL_NAME}'"
            )
            if not versions:
                return

            latest = max(versions, key=lambda v: int(v.version))
            model_uri = f"models:/{REGISTERED_MODEL_NAME}/{latest.version}"

            # Cargamos el estimador de scikit-learn
            self.model = mlflow.sklearn.load_model(model_uri)

            # Recuperamos la lista de features guardada en el run
            run = client.get_run(latest.run_id)
            features_json = run.data.params.get("features")
            if features_json:
                self.features = json.loads(features_json)
        except Exception as exc:
            print(f"No se pudo cargar un modelo previo desde MLflow: {exc}")

    @bentoml.api
    def predict(
        self,
        data,
    ):

        if self.model is None:
            raise InvalidArgument("Hay que cargar un modelo.")

        X = pd.DataFrame(data)
        return self.model.predict(X).tolist()

    @bentoml.api
    def train(
        self,
        algorithm: str,
        hyperparameters,
        target: str,
        lever_position: float, # LP
        features = None,
        custom = None,
    ):
        base_model = BaseModel(
            data = self.data, 
            algorithm = algorithm, 
            target = target,
            lever_position = lever_position, # LP
            hyperparameters=hyperparameters,
            features=features,
            metadata=custom,
            )

        metadata=base_model.train()

        #guardar en mlflow
        rmse = metadata["metrics"].get("rmse")
        rmse_txt = f" · RMSE {rmse:.5f}" if rmse is not None else ""
        nombre_experimento = (
            f"{metadata['algorithm']} · LP {lever_position:g} "
            f"· {metadata['target']}{rmse_txt}"
        )
        with mlflow.start_run(run_name=nombre_experimento) as run:
            # 1. Parámetros principales y de entrenamiento
            mlflow.log_params({
                "algorithm": metadata["algorithm"],
                "target": metadata["target"],
                "lever_position": lever_position,
                "features": json.dumps(metadata["features"]),
                **{f"train_{k}": v for k, v in metadata["training"].items() if v is not None},
            })

            # 2. Hiperparámetros del estimador (serializados a string para evitar errores con dicts/tuples)
            for k, v in metadata["hyperparameters"].items():
                mlflow.log_param(f"hp_{k}", v)

            # 3. Métricas de validación
            mlflow.log_metrics(metadata["metrics"])

            # 4. Métricas de validación cruzada (si se activó)
            for metric_name, values in metadata.get("cv_metrics", {}).items():
                mlflow.log_metric(f"cv_{metric_name}_mean", values["mean"])
                mlflow.log_metric(f"cv_{metric_name}_std", values["std"])

            # 5. Guardar y registrar el modelo entrenado (el pipeline o estimador de sklearn)
            mlflow.sklearn.log_model(
                sk_model=base_model.model,
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL_NAME,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            run_id = run.info.run_id

        # Actualizamos el modelo en memoria inmediatamente
        self.model = base_model.model
        self.features = base_model.features

        metadata["mlflow_run_id"] = run_id

        return metadata

    
    @bentoml.api
    def list_models(self):
        """Devuelve la lista de modelos registrados en MLflow."""
        client = mlflow.tracking.MlflowClient()
        try:
            versions = client.search_model_versions(
                f"name='{REGISTERED_MODEL_NAME}'"
            )
        except Exception:
            return []

        result = []
        for v in sorted(versions, key=lambda x: int(x.version), reverse=True):

            try:
                run = client.get_run(v.run_id)
                if run.info.lifecycle_stage == "deleted":
                    continue
            except Exception:
                continue

            params = run.data.params
            features_raw = params.get("features")
            result.append({
                "version": int(v.version),
                "run_id": v.run_id,
                "algorithm": params.get("algorithm", "desconocido"),
                "target": params.get("target", ""),
                "lever_position": float(params.get("lever_position", 0.0)),
                "features": json.loads(features_raw) if features_raw else [],
                "metrics": run.data.metrics,
            })
        return result

    @bentoml.api
    def load_model(self, version: int):
        """Carga en memoria una versión específica del modelo desde MLflow."""
        client = mlflow.tracking.MlflowClient()
        model_uri = f"models:/{REGISTERED_MODEL_NAME}/{version}"
        try:
            v_info = client.get_model_version(REGISTERED_MODEL_NAME, str(version))
            self.model = mlflow.sklearn.load_model(model_uri)
            run = client.get_run(v_info.run_id)
            features_json = run.data.params.get("features")
            self.features = json.loads(features_json) if features_json else None
            return {
                "status": "ok",
                "version": version,
                "features": self.features,
            }
        except Exception as exc:
            raise InvalidArgument(f"No se pudo cargar la versión {version}: {exc}")
