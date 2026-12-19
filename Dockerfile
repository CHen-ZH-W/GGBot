# GGBot Docker image
# Build: docker build -t ggbot .
# Run:   docker run -p 127.0.0.1:8080:8080 -v ~/.ggbot:/home/ggbot/.ggbot ggbot

FROM python:3.11-slim

# Create non-root user
RUN useradd --create-home --shell /bin/bash ggbot

WORKDIR /home/ggbot/app

# Install build dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy package and install
COPY pyproject.toml MANIFEST.in ./
COPY ggbot/ ggbot/
RUN pip install --no-cache-dir .

# Create data directory
RUN mkdir -p /home/ggbot/.ggbot/workspace && chown -R ggbot:ggbot /home/ggbot

USER ggbot

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')" || exit 1

CMD ["ggbot", "--host", "0.0.0.0", "--port", "8080"]
