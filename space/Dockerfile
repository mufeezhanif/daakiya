FROM ghcr.io/ggml-org/llama.cpp:server
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY . /app/daakiya
ENV MODEL_CACHE=/tmp/models PYTHONUNBUFFERED=1
EXPOSE 7860
ENTRYPOINT []
CMD ["python3", "/app/daakiya/start.py"]
