
# Mantenimiento basado en la condición de las plantas propulsoras navales

## Ejecución

### Streamlit
```bash
uv run streamlit run src/streamlit.py
```

### BentoML
```bash
uv run bentoml serve src.modelos.service:DecayCoefficientService --reload
```

### MLFlow
```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
