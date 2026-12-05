# Contenedor API-Ubuntu: FastAPI + obtención de datos + preparación de datos para el modelo.
# Etapas:
#   produccion  imagen que corre la API (la que usa compose por defecto)
#   pruebas     produccion + pytest y las pruebas automáticas
# Imagen base fijada por su huella (índice multiplataforma: sirve en amd64 y arm64).
FROM ubuntu:24.04@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2 AS produccion

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# Python del sistema (3.12 en Ubuntu 24.04) y curl para la comprobación de salud
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Entorno virtual: Ubuntu no permite instalar paquetes con pip en el Python del sistema
RUN python3 -m venv /opt/venv

WORKDIR /app
# requirements.txt: versiones exactas de todos los paquetes con su huella SHA-256 (generado de
# requirements.in con `make dependencias`). --require-hashes rechaza cualquier archivo distinto
# y --no-deps impide instalar algo que no esté en la lista; pip check confirma que está completa.
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements.txt \
    && pip check

COPY params.yaml .
COPY app ./app
COPY scripts ./scripts

# Ubuntu 24.04 trae el usuario sin privilegios "ubuntu"
USER ubuntu
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


FROM produccion AS pruebas
USER root
COPY requirements-dev.txt .
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements-dev.txt \
    && pip check
COPY tests ./tests
USER ubuntu
CMD ["pytest", "-q", "-p", "no:cacheprovider", "tests"]
