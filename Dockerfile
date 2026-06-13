FROM python:3.12-slim

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY pyproject.toml .
# We just copy it to build but wait we need the source code to build with pip install .
COPY . .

RUN pip install --no-cache-dir .[all]

# Create data directory
RUN mkdir -p /data

EXPOSE 8815

ENTRYPOINT ["semantic-kv-node", "--host", "0.0.0.0"]
