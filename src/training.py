# src/train.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
import mlflow
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from mlflow.models import infer_signature
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from urllib.parse import urlparse
from mlflow.tracking import MlflowClient

# ------------------ CONFIG ------------------
os.environ.setdefault('MLFLOW_TRACKING_URI', "https://dagshub.com/TahaShaikhh10/machinelearningpipeline.mlflow")
# Avoid hardcoding sensitive credentials in code!
os.environ.setdefault('MLFLOW_TRACKING_USERNAME', "TahaShaikhh10")
os.environ.setdefault('MLFLOW_TRACKING_PASSWORD', "bcd441fefded4edd7b1217aa2d2924161112a8b3")
# ---------------------------------------------

def hyperparamter_tuning(X_train, y_train, param_grid):
    rf = RandomForestClassifier()
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)
    return grid_search

# Load the parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))['train']

def train(data_path, model_path, random_state, n_estimators, max_depth):
    # Read data
    data = pd.read_csv(data_path)
    if 'Outcome' not in data.columns:
        raise KeyError(f"'Outcome' column not found in {data_path}. Columns: {list(data.columns)}")

    X = data.drop(columns=['Outcome'])
    y = data['Outcome']

    mlflow_tracking_uri = os.environ.get('MLFLOW_TRACKING_URI')
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)

    with mlflow.start_run() as run:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

        try:
            signature = infer_signature(X_train, y_train)
        except Exception:
            signature = None

        param_grid = {
            'n_estimators': [100, 200] if n_estimators is None else [n_estimators],
            'max_depth': [5, 10, None] if max_depth is None else [max_depth],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }

        grid_search = hyperparamter_tuning(X_train, y_train, param_grid)
        best_model = grid_search.best_estimator_

        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy score: {accuracy}")

        mlflow.log_metric("accuracy", float(accuracy))
        mlflow.log_param("best_n_estimators", int(grid_search.best_params_["n_estimators"]))
        mlflow.log_param("best_max_depth", str(grid_search.best_params_["max_depth"]))
        mlflow.log_param("best_min_samples_split", int(grid_search.best_params_["min_samples_split"]))
        mlflow.log_param("best_min_samples_leaf", int(grid_search.best_params_["min_samples_leaf"]))

        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred)

        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(best_model, f)

        mlflow.log_artifact(model_path, artifact_path="model_artifacts")

        if signature is not None:
            mlflow.set_tag("has_signature", "true")
        else:
            mlflow.set_tag("has_signature", "false")

        # ----------------- MODEL REGISTRATION -----------------
        client = MlflowClient()
        model_uri = f"runs:/{run.info.run_id}/model_artifacts/{os.path.basename(model_path)}"
        registered_model_name = "RandomForestPipeline"  # Change as needed

        # Create registered model if it doesn't exist
        try:
            client.get_registered_model(registered_model_name)
        except:
            client.create_registered_model(registered_model_name)

        # For the 0.75 run (old dataset/training)
        mlflow.set_experiment("RandomForestPipeline_v1")

        # For the 0.92 run (new dataset/training)
        mlflow.set_experiment("RandomForestPipeline_v2")

        # Create a model version in the registry
        mv = client.create_model_version(
            name=registered_model_name,
            source=model_uri,
            run_id=run.info.run_id
        )
        print(f"Model registered: {registered_model_name} v{mv.version}")
        # -------------------------------------------------------

        print(f"Model saved to {model_path}")
        print(f"Run ID: {run.info.run_id}")

if __name__=="__main__":
    train(params['data'], params['model'], params.get('random_state', 42),
          params.get('n_estimators', None), params.get('max_depth', None))
