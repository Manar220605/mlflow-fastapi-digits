# syntax=docker/dockerfile:1
# ^ Enables modern Dockerfile features, especially build SECRET mounts (used in step 3).

# Base image: Python 3.12 (same version the model was trained with).
# "slim" = minimal Debian, so the final image is smaller.
FROM python:3.12-slim

# Every following command runs inside /app in the container.
WORKDIR /app

# ---------------------------------------------------------------------------
# 1) Install dependencies
# ---------------------------------------------------------------------------
# Copy ONLY requirements.txt first. Docker caches each step ("layer"), so this slow
# install is reused on rebuilds unless requirements.txt itself changes.
COPY requirements.txt .
# --no-cache-dir: don't keep pip's download cache -> smaller image.
# --default-timeout / --retries: be patient on slow or unstable internet connections.
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt

# ---------------------------------------------------------------------------
# 2) Copy the application code
# ---------------------------------------------------------------------------
# Done after installing packages, so editing the code doesn't trigger a reinstall.
COPY download_model.py app.py ./

# ---------------------------------------------------------------------------
# 3) Fetch the LATEST registered model from DagsHub via MLflow, AT BUILD TIME
# ---------------------------------------------------------------------------
# Build-time settings with defaults; can be overridden with --build-arg (12-Factor config).
ARG MLFLOW_TRACKING_URI=https://dagshub.com/Manar220605/mlflow-fastapi-digits.mlflow
ARG MODEL_URI=models:/digits-model/latest
# Docker caches RUN steps; without this, a rebuild could silently reuse an OLD model.
# Passing a new value (e.g. a timestamp or CI run number) forces a fresh download.
ARG MODEL_CACHEBUST=0

# Expose the settings to the Python scripts. MODEL_DIR tells app.py where the model is.
ENV MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI} \
    MODEL_URI=${MODEL_URI} \
    MODEL_DIR=/app/model

# Secret mounts: the DagsHub username/token exist ONLY while this command runs and are
# NEVER stored in the image. (Using ARG/ENV for the token would leak it via `docker history`.)
# The secrets are provided by: docker build --secret id=mlflow_username,... --secret id=mlflow_password,...
RUN --mount=type=secret,id=mlflow_username,env=MLFLOW_TRACKING_USERNAME \
    --mount=type=secret,id=mlflow_password,env=MLFLOW_TRACKING_PASSWORD \
    echo "cachebust=${MODEL_CACHEBUST}" && python download_model.py

# ---------------------------------------------------------------------------
# 4) Run the API
# ---------------------------------------------------------------------------
# Documents that the app listens on port 8000 (published with: docker run -p 8000:8000).
EXPOSE 8000

# Start the FastAPI app with uvicorn.
# --host 0.0.0.0: accept connections from outside the container (127.0.0.1 would only
#                 accept connections from inside it).
# No --reload: that's for development only; containers run fixed code.
# No token needed here: the model is already baked into the image.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
