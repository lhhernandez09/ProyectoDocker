# Contenedor opcional de análisis exploratorio (JupyterLab).
# Lee la copia fija de data/snapshot, así que no necesita la base ni la API.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# /trabajo/notebooks y /trabajo/data se montan desde el repositorio (ver compose.yaml).
RUN useradd --create-home --uid 1000 analista \
    && mkdir -p /trabajo/notebooks /trabajo/data && chmod 777 /trabajo
USER analista
WORKDIR /trabajo
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--notebook-dir=/trabajo/notebooks"]
