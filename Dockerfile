FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY primerbench ./primerbench
RUN pip install --no-cache-dir . && groupadd --gid 10001 primerbench \
    && useradd --uid 10001 --gid 10001 --no-create-home primerbench \
    && mkdir -p /app/results && chown 10001:10001 /app/results
USER 10001:10001
ENTRYPOINT ["python", "-m", "primerbench"]
CMD ["--help"]
