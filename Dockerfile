# GPU image for full reproduction. Build: docker build -t reqstack .
# Run:   docker run --gpus all -v $PWD/data:/app/data -v $PWD/outputs:/app/outputs reqstack bash scripts/run_pipeline.sh
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[augment,api]"
COPY . .
ENV PYTHONUNBUFFERED=1
CMD ["bash", "scripts/run_smoke.sh"]
