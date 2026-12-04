# d1-serve-fast: LiquidAI d1-2B over HTTP, faster. The versions are the ones measured in results/benchmark.md.
FROM python:3.12-slim-bookworm

# gcc builds Triton's kernel launchers at startup; libgomp for PyTorch's CPU ops
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir torchao==0.17.0 transformers==5.22.1 accelerate==1.16.0 huggingface_hub==2.4.0 tokenizers==0.23.3 \
    safetensors==0.8.0 pillow==12.3.0 numpy==2.5.4

COPY d1_serve_fast /app/d1_serve_fast
WORKDIR /app

# The checkpoint (d1-2B or d1-Omni-2B) is mounted at /models/checkpoint; the compile caches persist in /cache
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    TRITON_CACHE_DIR=/cache/triton

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=40m \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"
CMD ["python", "-m", "d1_serve_fast", "--checkpoint", "/models/checkpoint", "--host", "0.0.0.0", "--port", "8080", \
     "--fast-pictures"]
