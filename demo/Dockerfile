# The demo's code and its Python packages. No model weights: the first run downloads them into /models.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home demo && mkdir /models && chown demo /models
COPY server.py index.html ./
COPY samples ./samples
USER demo
ENV HF_HOME=/models HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
VOLUME /models
EXPOSE 8000
CMD ["python", "server.py"]
