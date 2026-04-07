FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

# inference.py is the submission entrypoint — it auto-starts backend_api.py as a subprocess
CMD ["python", "inference.py"]
