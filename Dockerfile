FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_BACKEND=openvino \
    NLU_THREADS=4 \
    NVA_HOST=0.0.0.0 \
    NVA_PORT=7860

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY configs ./configs
COPY src ./src

RUN pip install --no-cache-dir ".[demo]"

EXPOSE 7860

CMD ["python", "-m", "nano_voice_agent.demo.web", "--host", "0.0.0.0", "--port", "7860"]
