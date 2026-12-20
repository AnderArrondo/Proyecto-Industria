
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

## Posible Problema con MLFlow

Para que MLFlow funcione correctamente, este guarda los modelos en la carpeta "mlruns", donde luego mediante el propio código de MLFlow se le asigna un nombre y es a ese nombre al que se le llama desde BentoML. De aqui surge un problema, MLFlow asigna rutas absolutas, hemos intentado cambiarlo pero no lo hemos conseguido. 

Estas rutas absolutas provocan que no podamos mantener los modelos de MLFlow entrenados en un dispositivo a otro dispositivo.Para mantenerlos habría que descargarlo y volver a subirlo a MLFlow manualmente o ejecutar código complejo que cambie manualmente las rutas internas de MLFLow.

Para que el docente no tenga problemas con esto hemos decidido que dejaremos MLFlow vacío para que no salten errores en el streamlit y según el docente vaya entrenando modelos, será cuando se le muestren en el MLFlow.