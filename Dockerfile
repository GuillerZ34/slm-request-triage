FROM python:3.11-slim
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-serve.txt /tmp/requirements-serve.txt
RUN pip install --no-cache-dir -r /tmp/requirements-serve.txt

# non-root user (also what Hugging Face Spaces expects)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface ADAPTER_DIR=models/adapter_v2
WORKDIR /home/user/app

# bake the base model into the image, then run fully offline
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
ENV HF_HUB_OFFLINE=1

COPY --chown=user src ./src
COPY --chown=user models/adapter_v2 ./models/adapter_v2
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
