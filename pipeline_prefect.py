import argparse
import os
import subprocess
import sys

import pandas as pd
from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

# RQ étape 04 : ne cibler que ces 3 fichiers
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/selmiroua/ml_project.git"
GENERATED = ["model.joblib", "scaler.joblib", "predictions.csv"]


def run_cmd(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    subprocess.run(cmd, check=True)


# ---------- Étape 06 : récupération du projet ----------
@task(name="Récupérer le projet")
def git_sync():
    """Clone ou met à jour le dépôt avant toute autre étape."""
    if os.path.isdir(".git"):
        run_cmd(["git", "pull", "--ff-only", "origin", "main"])
    else:
        run_cmd(["git", "init"])
        run_cmd(["git", "remote", "add", "origin", REPO_URL])
        run_cmd(["git", "pull", "origin", "main"])


# ---------- Étape 02 (2.1) : tasks ----------
@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


# ---------- Étape 04 : suivi du code ----------
@task(name="Formatage du code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code")
def quality_code():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=88", *FILES])


@task(name="Sécurité du code")
def security_code():
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *FILES])


@task(name="Tests unitaires")
def unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "tests/", "-v"])


# ---------- Étape 02 (2.1) : données et modèle ----------
@task(name="Préparation des données")
def task_prepare():
    return prepare_data()


@task(name="Entraînement du modèle")
def task_train(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def task_save(model):
    save_model(model)


@task(name="Charger le modèle")
def task_load():
    return load_model()


@task(name="Évaluer le modèle")
def task_evaluate(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task(name="Prédiction")
def task_predict(model, X_test, output="predictions.csv"):
    preds = model.predict(X_test)
    pd.DataFrame({"prediction": preds}).to_csv(output, index=False)
    return preds


@task(name="Nettoyer les fichiers générés")
def clean_artifacts():
    for name in GENERATED:
        if os.path.exists(name):
            os.remove(name)


# ---------- Étape 02 (2.2) : flows ----------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train")
def train_flow():
    X_train, _, y_train, _ = task_prepare()
    model = task_train(X_train, y_train)
    task_save(model)


@flow(name="evaluate")
def evaluate_flow():
    _, X_test, _, y_test = task_prepare()
    model = task_load()
    task_evaluate(model, X_test, y_test)


@flow(name="predict")
def predict_flow():
    _, X_test, _, _ = task_prepare()
    model = task_load()
    return task_predict(model, X_test)


@flow(name="clean")
def clean_flow():
    clean_artifacts()


@flow(name="all")
def all_flow():
    git_sync()
    install_dependencies()
    code_flow()
    X_train, X_test, y_train, y_test = task_prepare()
    model = task_train(X_train, y_train)
    task_save(model)
    task_evaluate(model, X_test, y_test)


# ---------- Étape 03 : lancement en ligne de commande ----------
FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "clean": clean_flow,
    "all": all_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
