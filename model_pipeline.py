"""Pipeline ML modulaire - Prédiction du churn (Churn_Modelling.csv).

Chaque traitement de préparation des données est une fonction indépendante :
load_data -> clean_data -> encode_data -> split_features_target
-> split_data -> scale_data.
prepare_data() les enchaîne toutes.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Préparation des données : une fonction = un traitement
# ---------------------------------------------------------------------------
def load_data(data_path="Churn_Modelling.csv"):
    """Charge le fichier CSV et retourne un DataFrame."""
    return pd.read_csv(data_path)


def clean_data(data, columns_to_drop=("Surname", "Geography")):
    """Supprime les colonnes inutiles et les lignes avec valeurs manquantes."""
    data = data.drop(columns=list(columns_to_drop))
    return data.dropna()


def encode_data(data):
    """Encode la colonne catégorielle 'Gender' en 0/1."""
    data = data.copy()
    data["Gender"] = LabelEncoder().fit_transform(data["Gender"])
    return data


def split_features_target(data):
    """Sépare les caractéristiques X de la cible y ('Exited')."""
    X = data.drop(columns=["Exited", "RowNumber", "CustomerId"])
    y = data["Exited"]
    return X, y


def split_data(X, y, test_size=0.2, random_state=1):
    """Découpe en jeu d'entraînement (80 %) et de test (20 %)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def scale_data(x_train, x_test, scaler_path="scaler.joblib"):
    """Normalise les données et sauvegarde le scaler.

    Le scaler est ajusté (fit) sur le train uniquement, puis appliqué au test.
    """
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled


def prepare_data(data_path="Churn_Modelling.csv", scaler_path="scaler.joblib"):
    """Enchaîne tous les traitements de préparation.

    Returns:
        x_train_scaled, x_test_scaled, y_train, y_test
    """
    data = load_data(data_path)
    data = clean_data(data)
    data = encode_data(data)
    X, y = split_features_target(data)
    x_train, x_test, y_train, y_test = split_data(X, y)
    x_train_scaled, x_test_scaled = scale_data(x_train, x_test, scaler_path)
    return x_train_scaled, x_test_scaled, y_train, y_test


# ---------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------
def train_model(x_train, y_train):
    """Entraîne un RandomForest et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Calcule et affiche l'accuracy du modèle sur le jeu de test."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Prédit à partir de features déjà normalisées."""
    model = joblib.load(model_path)
    return model.predict(features)
