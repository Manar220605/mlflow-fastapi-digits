"""Train RandomForest models on the digits dataset and log them to DagsHub with MLflow."""
import dagshub
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1) Point MLflow at your DagsHub repo (tracking server + model registry)
dagshub.init(repo_owner="Manar220605", repo_name="mlflow-fastapi-digits", mlflow=True)

# 2) Group all runs under one experiment (created if it doesn't exist)
mlflow.set_experiment("digits-random-forest")

MODEL_NAME = "digits-model"  # the name in the Model Registry

# 3) Data: 8x8 images of handwritten digits -> 64 numbers (0-16) per image
data = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)


def train_and_log(n_estimators, max_depth, run_name):
    with mlflow.start_run(run_name=run_name):
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))

        # inputs (params) and outputs (metrics)
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", accuracy)

        # save the model AND register it -> creates a new version of "digits-model"
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train[:1],
            registered_model_name=MODEL_NAME,
        )
        print(f"{run_name}: n_estimators={n_estimators}, max_depth={max_depth}, accuracy={accuracy:.4f}")


if __name__ == "__main__":
    train_and_log(n_estimators=20, max_depth=5, run_name="rf-small")
    train_and_log(n_estimators=100, max_depth=10, run_name="rf-large")