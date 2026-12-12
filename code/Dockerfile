FROM python:3.12.12-slim
WORKDIR study
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
ENTRYPOINT ["python","ulcer.py"]
