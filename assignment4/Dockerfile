FROM python:3.11-slim AS dependencies

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM dependencies

COPY main.py .
COPY generator.pth diffusion.pth energy.pth ./
COPY helper_lib/ ./helper_lib/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
