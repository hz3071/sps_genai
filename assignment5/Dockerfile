FROM python:3.11-slim AS base

WORKDIR /app
ENV HF_HOME=/opt/hf PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu \
    && pip install --no-cache-dir -r requirements.txt

RUN python -c 'from huggingface_hub import snapshot_download; snapshot_download("openai-community/gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e", allow_patterns=["model.safetensors", "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json"])'

FROM base

COPY main.py model.py bigram_model.py train_qa.py train_rl.py train_rnn.py ./
COPY checkpoints/ checkpoints/
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
