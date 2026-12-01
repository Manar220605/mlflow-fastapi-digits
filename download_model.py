"""Download the latest registered model from DagsHub (MLflow) into ./model."""
import os

import mlflow

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "https://dagshub.com/Manar220605/mlflow-fastapi-digits.mlflow",
)
MODEL_URI = os.getenv("MODEL_URI", "models:/digits-model/latest")
DEST_DIR = os.getenv("MODEL_DIR", "model")

mlflow.set_tracking_uri(TRACKING_URI)
path = mlflow.artifacts.download_artifacts(artifact_uri=MODEL_URI, dst_path=DEST_DIR)
print(f"Downloaded {MODEL_URI} to {path}")