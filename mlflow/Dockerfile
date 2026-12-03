# Contenedor MLflow: registro de experimentos (parámetros, métricas, artefactos) y de modelos.
# Guarda todo en el volumen /mlflow: la base de metadatos (SQLite) y los artefactos.
# --allowed-hosts: la API lo consulta como mlflow:5000 y el navegador como localhost.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Usuario sin privilegios. El volumen nuevo hereda el dueño de /mlflow.
RUN useradd --create-home --uid 1000 mlflow \
    && mkdir -p /mlflow/artefactos \
    && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow

EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--workers", "1", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artefactos", \
     "--allowed-hosts", "mlflow:5000,localhost:*,127.0.0.1:*"]
