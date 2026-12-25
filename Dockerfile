FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Train the model with the same library versions that are used for inference
COPY train.py .
COPY data/cicd_build_training_dataset.csv data/
RUN python train.py

COPY inference.py .
COPY data/cicd_build_test_data.csv /app/sample/
COPY data/cicd_build_test_data.csv /input/data/
RUN mkdir -p /output
EXPOSE 8080
CMD ["python", "inference.py"]
