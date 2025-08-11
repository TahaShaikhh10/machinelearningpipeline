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

# Load the parameters from params.yaml

params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path, model_path):
    data = pd.read_csv(data_path)
    X = data.drop(columns=['Outcome'])
    y = data['Outcome']

    mlflow.set_tracking_uri("https://dagshub.com/TahaShaikhh10/machinelearningpipeline.mlflow")

    # Load the model
    model = pickle.load(open(model_path, 'rb'))
    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)
    print(f"Model Accuracy: {accuracy}")

    # Calculate metrics
    accuracy = accuracy_score(y, predictions)
    cm = confusion_matrix(y, predictions)
    report = classification_report(y, predictions, output_dict=True)

     # Log metrics to MLflow/DagsHub
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_dict({"confusion_matrix": cm.tolist()}, "confusion_matrix.json")
    mlflow.log_dict(report, "classification_report.json")

if __name__ == "__main__":
    evaluate(params["data"], params["model"])
    print("Evaluation complete.")