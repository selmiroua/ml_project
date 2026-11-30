import pipeline_prefect as pp

DATA = ("Xtr", "Xte", "ytr", "yte")


def _capture(monkeypatch):
    calls = []
    monkeypatch.setattr(pp, "run_cmd", lambda cmd: calls.append(cmd))
    return calls


# ---------- Utilitaire ----------
def test_run_cmd_calls_subprocess(monkeypatch):
    seen = {}

    def fake_run(cmd, check):
        seen["cmd"] = cmd
        seen["check"] = check

    monkeypatch.setattr(pp.subprocess, "run", fake_run)
    pp.run_cmd(["echo", "hi"])
    assert seen == {"cmd": ["echo", "hi"], "check": True}


def test_files_limited_to_project():
    assert pp.FILES == ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


# ---------- git_sync ----------
def test_git_sync_pull_when_repo_exists(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setattr(pp.os.path, "isdir", lambda p: True)
    pp.git_sync.fn()
    assert calls == [["git", "pull", "--ff-only", "origin", "main"]]


def test_git_sync_clones_when_no_repo(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setattr(pp.os.path, "isdir", lambda p: False)
    pp.git_sync.fn()
    assert calls[0] == ["git", "init"]
    assert calls[1][:3] == ["git", "remote", "add"]
    assert calls[2] == ["git", "pull", "origin", "main"]


# ---------- Tasks : dépendances et code ----------
def test_install_dependencies(monkeypatch):
    calls = _capture(monkeypatch)
    pp.install_dependencies.fn()
    assert "pip" in calls[0] and "requirements.txt" in calls[0]


def test_format_code(monkeypatch):
    calls = _capture(monkeypatch)
    pp.format_code.fn()
    assert "black" in calls[0]
    assert all(f in calls[0] for f in pp.FILES)


def test_quality_code(monkeypatch):
    calls = _capture(monkeypatch)
    pp.quality_code.fn()
    assert "flake8" in calls[0]
    assert all(f in calls[0] for f in pp.FILES)


def test_security_code(monkeypatch):
    calls = _capture(monkeypatch)
    pp.security_code.fn()
    assert "bandit" in calls[0]
    assert all(f in calls[0] for f in pp.FILES)


def test_unit_tests(monkeypatch):
    calls = _capture(monkeypatch)
    pp.unit_tests.fn()
    assert "pytest" in calls[0]


# ---------- Tasks : données et modèle ----------
def test_task_prepare(monkeypatch):
    monkeypatch.setattr(pp, "prepare_data", lambda: DATA)
    assert pp.task_prepare.fn() == DATA


def test_task_train(monkeypatch):
    monkeypatch.setattr(pp, "train_model", lambda X, y: f"MODEL({X},{y})")
    assert pp.task_train.fn("Xtr", "ytr") == "MODEL(Xtr,ytr)"


def test_task_save(monkeypatch):
    saved = []
    monkeypatch.setattr(pp, "save_model", lambda m: saved.append(m))
    pp.task_save.fn("MODEL")
    assert saved == ["MODEL"]


def test_task_load(monkeypatch):
    monkeypatch.setattr(pp, "load_model", lambda: "MODEL")
    assert pp.task_load.fn() == "MODEL"


def test_task_evaluate(monkeypatch):
    monkeypatch.setattr(pp, "evaluate_model", lambda m, X, y: {"acc": 0.9})
    assert pp.task_evaluate.fn("MODEL", "Xte", "yte") == {"acc": 0.9}


def test_task_predict_writes_csv(tmp_path):
    class FakeModel:
        def predict(self, X):
            return [1, 0]

    out = tmp_path / "predictions.csv"
    assert pp.task_predict.fn(FakeModel(), "Xte", str(out)) == [1, 0]
    assert out.read_text().split() == ["prediction", "1", "0"]


def test_clean_artifacts_removes_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in pp.GENERATED:
        (tmp_path / name).write_text("x")
    pp.clean_artifacts.fn()
    assert not any((tmp_path / n).exists() for n in pp.GENERATED)


def test_clean_artifacts_when_nothing_to_clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pp.clean_artifacts.fn()  # ne doit pas lever d'erreur


# ---------- Flows : ordre des appels ----------
def _fake_tasks(monkeypatch, order):
    def make(name, ret=None):
        def f(*args):
            order.append(name)
            return ret

        return f

    for name in [
        "git_sync",
        "install_dependencies",
        "format_code",
        "quality_code",
        "security_code",
        "unit_tests",
        "task_save",
        "task_evaluate",
        "task_predict",
        "clean_artifacts",
    ]:
        monkeypatch.setattr(pp, name, make(name))
    monkeypatch.setattr(pp, "task_prepare", make("task_prepare", DATA))
    monkeypatch.setattr(pp, "task_train", make("task_train", "MODEL"))
    monkeypatch.setattr(pp, "task_load", make("task_load", "MODEL"))


def test_install_flow(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    pp.install_flow.fn()
    assert order == ["install_dependencies"]


def test_code_flow_order(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    pp.code_flow.fn()
    assert order == ["format_code", "quality_code", "security_code", "unit_tests"]


def test_train_flow_order(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    pp.train_flow.fn()
    assert order == ["task_prepare", "task_train", "task_save"]


def test_evaluate_flow_order(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    pp.evaluate_flow.fn()
    assert order == ["task_prepare", "task_load", "task_evaluate"]


def test_predict_flow_order(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    pp.predict_flow.fn()
    assert order == ["task_prepare", "task_load", "task_predict"]


def test_clean_flow(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    pp.clean_flow.fn()
    assert order == ["clean_artifacts"]


def test_all_flow_git_first_then_code_before_data(monkeypatch):
    order = []
    _fake_tasks(monkeypatch, order)
    monkeypatch.setattr(pp, "code_flow", lambda: order.append("code_flow"))
    pp.all_flow.fn()
    assert order == [
        "git_sync",
        "install_dependencies",
        "code_flow",
        "task_prepare",
        "task_train",
        "task_save",
        "task_evaluate",
    ]


def test_flows_registry():
    assert set(pp.FLOWS) == {
        "install",
        "code",
        "train",
        "entrainement",
        "evaluate",
        "predict",
        "clean",
        "all",
    }


# ---------- Cas limites supplémentaires ----------
def test_run_cmd_raises_on_failure():
    import pytest

    with pytest.raises(pp.subprocess.CalledProcessError):
        pp.run_cmd(["false"])


def test_task_predict_empty_input(tmp_path):
    class Empty:
        def predict(self, X):
            return []

    out = tmp_path / "p.csv"
    assert pp.task_predict.fn(Empty(), "X", str(out)) == []
    assert out.read_text().split() == ["prediction"]
