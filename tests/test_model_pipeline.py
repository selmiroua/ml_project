import numpy as np
import pandas as pd
import pytest

import model_pipeline as mp


def make_df(n=100):
    """Petit jeu de données synthétique au format Churn_Modelling."""
    rng = np.random.RandomState(0)
    return pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Smith"] * n,
            "CreditScore": rng.randint(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.randint(18, 80, n),
            "Tenure": rng.randint(0, 10, n),
            "Balance": rng.rand(n) * 100000,
            "NumOfProducts": rng.randint(1, 4, n),
            "HasCrCard": rng.randint(0, 2, n),
            "IsActiveMember": rng.randint(0, 2, n),
            "EstimatedSalary": rng.rand(n) * 100000,
            "Exited": [0, 1] * (n // 2),
        }
    )


def make_prepared(tmp_path):
    csv = tmp_path / "data.csv"
    make_df().to_csv(csv, index=False)
    return mp.prepare_data(str(csv), str(tmp_path / "scaler.joblib"))


# ---------- load_data ----------
def test_load_data(tmp_path):
    csv = tmp_path / "data.csv"
    make_df(20).to_csv(csv, index=False)
    df = mp.load_data(str(csv))
    assert isinstance(df, pd.DataFrame) and len(df) == 20


def test_load_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.load_data(str(tmp_path / "absent.csv"))


# ---------- clean_data ----------
def test_clean_data_drops_columns():
    df = mp.clean_data(make_df())
    assert "Surname" not in df.columns and "Geography" not in df.columns


def test_clean_data_drops_missing_values():
    df = make_df()
    df.loc[0, "Age"] = np.nan
    assert len(mp.clean_data(df)) == len(df) - 1


def test_clean_data_keeps_columns_when_none_to_drop():
    df = mp.clean_data(make_df(), columns_to_drop=())
    assert "Surname" in df.columns


# ---------- encode_data ----------
def test_encode_data_no_text_columns():
    df = mp.encode_data(mp.clean_data(make_df()))
    assert len(df) == 100
    assert not any(df.dtypes == object)


# ---------- split_features_target ----------
def test_split_features_target():
    df = mp.encode_data(mp.clean_data(make_df()))
    X, y = mp.split_features_target(df)
    assert len(X) == len(y) == len(df)
    assert "Exited" not in X.columns


# ---------- split_data ----------
def test_split_data_sizes():
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([0, 1] * 50)
    X_tr, X_te, y_tr, y_te = mp.split_data(X, y, test_size=0.2, random_state=1)
    assert len(X_tr) == 80 and len(X_te) == 20
    assert len(y_tr) == 80 and len(y_te) == 20


def test_split_data_reproducible():
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([0, 1] * 50)
    first = mp.split_data(X, y, random_state=1)
    second = mp.split_data(X, y, random_state=1)
    assert first[1].equals(second[1])


def test_split_data_half():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series([0, 1] * 5)
    X_tr, X_te, _, _ = mp.split_data(X, y, test_size=0.5)
    assert len(X_tr) == len(X_te) == 5


# ---------- scale_data ----------
def test_scale_data_shapes_and_saves_scaler(tmp_path):
    x_train = np.random.RandomState(0).rand(40, 3) * 100
    x_test = np.random.RandomState(1).rand(10, 3) * 100
    path = tmp_path / "scaler.joblib"
    tr, te = mp.scale_data(x_train, x_test, str(path))
    assert tr.shape == (40, 3) and te.shape == (10, 3)
    assert abs(np.mean(tr)) < 1e-6
    assert path.exists()


def test_scale_data_constant_column(tmp_path):
    x_train = np.column_stack([np.ones(20), np.arange(20)])
    x_test = np.column_stack([np.ones(5), np.arange(5)])
    tr, _ = mp.scale_data(x_train, x_test, str(tmp_path / "s.joblib"))
    assert not np.isnan(tr).any()


# ---------- prepare_data ----------
def test_prepare_data(tmp_path):
    x_tr, x_te, y_tr, y_te = make_prepared(tmp_path)
    assert len(x_tr) + len(x_te) == 100
    assert len(x_tr) == len(y_tr) and len(x_te) == len(y_te)
    assert (tmp_path / "scaler.joblib").exists()


# ---------- train_model ----------
def test_train_model(tmp_path):
    x_tr, x_te, y_tr, _ = make_prepared(tmp_path)
    model = mp.train_model(x_tr, y_tr)
    assert hasattr(model, "predict")
    assert len(model.predict(x_te)) == len(x_te)


# ---------- evaluate_model ----------
def test_evaluate_model_returns_accuracy(tmp_path):
    x_tr, x_te, y_tr, y_te = make_prepared(tmp_path)
    acc = mp.evaluate_model(mp.train_model(x_tr, y_tr), x_te, y_te)
    assert 0.0 <= acc <= 1.0


# ---------- save_model / load_model ----------
def test_save_and_load_model(tmp_path):
    x_tr, x_te, y_tr, _ = make_prepared(tmp_path)
    model = mp.train_model(x_tr, y_tr)
    path = tmp_path / "model.joblib"
    mp.save_model(model, str(path))
    assert path.exists()
    loaded = mp.load_model(str(path))
    assert (loaded.predict(x_te) == model.predict(x_te)).all()


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.load_model(str(tmp_path / "absent.joblib"))


# ---------- predict ----------
def test_predict(tmp_path):
    x_tr, x_te, y_tr, _ = make_prepared(tmp_path)
    path = tmp_path / "model.joblib"
    mp.save_model(mp.train_model(x_tr, y_tr), str(path))
    assert len(mp.predict(x_te, str(path))) == len(x_te)


def test_predict_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.predict(np.zeros((1, 3)), str(tmp_path / "absent.joblib"))


# ---------- Cas limites supplémentaires ----------
class _Perfect:
    def predict(self, X):
        return np.array([1, 0, 1, 0])


def test_encode_data_single_row():
    df = mp.encode_data(mp.clean_data(make_df(2)))
    assert len(df) == 2
    assert not any(df.dtypes == object)


def test_split_features_target_two_rows():
    df = mp.encode_data(mp.clean_data(make_df(2)))
    X, y = mp.split_features_target(df)
    assert len(X) == len(y) == 2


def test_split_data_invalid_test_size():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series([0, 1] * 5)
    with pytest.raises(ValueError):
        mp.split_data(X, y, test_size=1.5)


def test_prepare_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.prepare_data(str(tmp_path / "absent.csv"), str(tmp_path / "s.joblib"))


def test_train_model_mismatched_lengths():
    with pytest.raises(ValueError):
        mp.train_model(np.zeros((5, 2)), np.array([0, 1, 0]))


def test_evaluate_model_perfect_and_worst():
    y = np.array([1, 0, 1, 0])
    assert mp.evaluate_model(_Perfect(), np.zeros((4, 1)), y) == 1.0
    assert mp.evaluate_model(_Perfect(), np.zeros((4, 1)), 1 - y) == 0.0


def test_save_model_unwritable_path(tmp_path):
    with pytest.raises(OSError):
        mp.save_model(_Perfect(), str(tmp_path / "no_dir" / "m.joblib"))
