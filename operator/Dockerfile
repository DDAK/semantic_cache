FROM python:3.12-slim

WORKDIR /operator

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY operator.py .

ENTRYPOINT ["kopf", "run", "/operator/operator.py", "--verbose"]
