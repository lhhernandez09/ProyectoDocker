# Contenedor opcional de análisis exploratorio (JupyterLab).
# Lee la copia fija de data/snapshot, así que no necesita la base ni la API.
# Imagen base fijada por su huella (índice multiplataforma: sirve en amd64 y arm64).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# requirements.txt: versiones exactas de todos los paquetes con su huella SHA-256 (generado de
# requirements.in con `make dependencias`). --require-hashes rechaza cualquier archivo distinto
# y --no-deps impide instalar algo que no esté en la lista; pip check confirma que está completa.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.txt \
    && pip check

# /trabajo/notebooks y /trabajo/data se montan desde el repositorio (ver compose.yaml).
RUN useradd --create-home --uid 1000 analista \
    && mkdir -p /trabajo/notebooks /trabajo/data && chmod 777 /trabajo
USER analista
WORKDIR /trabajo
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--notebook-dir=/trabajo/notebooks"]
