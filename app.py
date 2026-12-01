"""FastAPI app serving the digits model with a single /predict endpoint."""
import os
from pathlib import Path

import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_DIR = os.getenv("MODEL_DIR", "model")


def find_model_dir(root: str) -> str:
    """Return the folder that contains the MLmodel file (MLflow's model descriptor)."""
    for mlmodel in Path(root).rglob("MLmodel"):
        return str(mlmodel.parent)
    raise RuntimeError(f"No MLflow model found in '{root}'. Run download_model.py first.")


# Load once at startup, not on every request
model = mlflow.pyfunc.load_model(find_model_dir(MODEL_DIR))

app = FastAPI(title="Digits classifier")


class DigitImage(BaseModel):
    pixels: list[float] = Field(
        ..., min_length=64, max_length=64,
        description="8x8 image flattened to 64 values, each 0-16",
    )


@app.post("/predict")
def predict(image: DigitImage):
    x = np.array(image.pixels, dtype=np.float64).reshape(1, -1)  # shape (1, 64)
    prediction = model.predict(x)
    return {"prediction": int(prediction[0])}
