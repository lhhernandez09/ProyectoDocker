# Contenedor MLflow: registro de experimentos (parámetros, métricas, artefactos) y de modelos.
# Guarda todo en el volumen /mlflow: la base de metadatos (SQLite) y los artefactos.
# --allowed-hosts: la API lo consulta como mlflow:5000 y el navegador como localhost.
# Imagen base fijada por su huella (índice multiplataforma: sirve en amd64 y arm64).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# requirements.txt: versiones exactas de todos los paquetes con su huella SHA-256 (generado de
# requirements.in con `make dependencias`). --require-hashes rechaza cualquier archivo distinto
# y --no-deps impide instalar algo que no esté en la lista; pip check confirma que está completa.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.txt \
    && pip check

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
