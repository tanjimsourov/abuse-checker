FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 PIP_DISABLE_PIP_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY tools/requirements-content-checker.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126 \
 && python -m pip install --no-cache-dir -r /app/requirements.txt \
 && python -m pip install --no-cache-dir --no-deps nudenet==3.4.2 \
 && python -c "import torch, torchvision, cv2, transformers, nudenet, onnxruntime as ort; assert torch.version.cuda == '12.6'; assert ort.__version__ == '1.20.1'; assert 'CUDAExecutionProvider' in ort.get_available_providers()"
COPY tools /app/tools
COPY config /app/config
ENTRYPOINT ["/bin/sh", "/app/tools/entrypoint.sh"]
CMD ["--source", "/app/inputs"]
