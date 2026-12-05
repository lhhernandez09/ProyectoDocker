# Contenedor Python-Dash: dashboard de visualización
# Imagen base fijada por su huella (índice multiplataforma: sirve en amd64 y arm64).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# requirements.txt: versiones exactas de todos los paquetes con su huella SHA-256 (generado de
# requirements.in con `make dependencias`). --require-hashes rechaza cualquier archivo distinto
# y --no-deps impide instalar algo que no esté en la lista; pip check confirma que está completa.
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements.txt \
    && pip check

COPY app.py .
COPY assets ./assets

RUN useradd --create-home dash
USER dash
EXPOSE 8050
CMD ["gunicorn", "--bind", "0.0.0.0:8050", "--workers", "2", "--timeout", "60", "app:server"]
