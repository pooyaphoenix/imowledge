FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]" && useradd -m app && mkdir /data && chown app /data
USER app
ENV IMOWLEDGE_DATA=/data
EXPOSE 8000
CMD ["imowledge", "serve", "--host", "0.0.0.0"]
