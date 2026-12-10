# Aplicación Streamlit para análisis financiero y predicción de quiebra empresarial

Dashboard interactivo que explora el conjunto de datos financiero incluido, permite probar un modelo de clasificación y exporta un reporte de empresas filtradas por riesgo estimado.

> **Importante:** es una herramienta demostrativa/educativa, no asesoría financiera ni un sistema validado para decisiones reales. La aplicación actual presenta limitaciones de evaluación descritas abajo.

## Requisitos

- Python 3.10 o superior
- pip

## Instalación y ejecución

Clona el repositorio y ejecuta estos comandos desde su directorio raíz:

```bash
python -m venv .venv
```

Activa el entorno virtual:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Instala las dependencias e inicia Streamlit:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run appy.py
```

La aplicación espera `dataset_limpio.csv` en el directorio raíz. El repositorio ya incluye ese archivo. Si ejecutas la app desde otro directorio, vuelve primero a la raíz del proyecto.

## Contenido

- `appy.py`: aplicación Streamlit.
- `dataset_limpio.csv`: datos utilizados por el dashboard; la columna objetivo esperada es `Bankrupt?`.
- `requirements.txt`: dependencias de ejecución.

Los archivos `best_bankruptcy_model.pkl` y `fitted_scaler.pkl` no son necesarios para iniciar: si no existen, la aplicación intenta entrenar y guardar un modelo al arrancar. No se deben cargar archivos pickle de fuentes no confiables.

## Limitaciones conocidas

- La pestaña de evaluación muestra cifras escritas directamente en el código; **no** son calculadas a partir de una partición de prueba reproducible y no deben interpretarse como métricas verificadas del modelo.
- El entrenamiento de respaldo usa todo el dataset y la pestaña de reportes calcula predicciones sobre esos mismos datos. Esas puntuaciones son dentro de muestra y pueden ser demasiado optimistas; no son una estimación fiable del rendimiento en empresas nuevas.
- Los valores de entrada del simulador modifican algunos indicadores y mantienen el resto en sus medias. El resultado depende del modelo y de esa suposición simplificadora.
- Los resultados son estimaciones, no diagnósticos concluyentes. Antes de usar el sistema fuera de una demostración, se requiere una evaluación independiente, validación temporal/externa, calibración y revisión de posibles sesgos.

## Datos

Antes de publicar o redistribuir el dataset, verifica su licencia, procedencia y que no contenga información confidencial. La aplicación asume que las columnas financieras son numéricas y que `Bankrupt?` contiene las etiquetas binarias 0/1.
