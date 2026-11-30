import deploiement_prefect as dp


def _cron(dep):
    """Retourne (cron, timezone) du premier planning du déploiement."""
    schedule = dep.schedules[0].schedule
    return schedule.cron, schedule.timezone


# ---------- Planifiés ----------
def test_all_every_night_2am_tunis():
    assert dp.all_dep.name == "ml-pipeline-all"
    assert _cron(dp.all_dep) == ("0 2 * * *", "Africa/Tunis")


def test_train_every_monday_3am_tunis():
    assert dp.train_dep.name == "ml-pipeline-train"
    assert _cron(dp.train_dep) == ("0 3 * * 1", "Africa/Tunis")


def test_predict_every_hour_tunis():
    assert dp.predict_dep.name == "ml-pipeline-predict"
    assert _cron(dp.predict_dep) == ("0 * * * *", "Africa/Tunis")


# ---------- Lancement manuel uniquement ----------
def test_evaluate_manual_only():
    assert dp.evaluate_dep.name == "ml-pipeline-evaluate"
    assert not dp.evaluate_dep.schedules


def test_install_manual_only():
    assert dp.install_dep.name == "ml-pipeline-install"
    assert not dp.install_dep.schedules


def test_clean_manual_only():
    assert dp.clean_dep.name == "ml-pipeline-clean"
    assert not dp.clean_dep.schedules


def test_code_manual_only():
    assert dp.code_dep.name == "ml-pipeline-code"
    assert not dp.code_dep.schedules


# ---------- Tags ----------
def test_tags():
    assert "full-pipeline" in dp.all_dep.tags
    assert "training" in dp.train_dep.tags
    assert "prediction" in dp.predict_dep.tags
    assert "maintenance" in dp.clean_dep.tags
    assert "code-quality" in dp.code_dep.tags
    deps = [
        dp.all_dep,
        dp.train_dep,
        dp.predict_dep,
        dp.evaluate_dep,
        dp.install_dep,
        dp.clean_dep,
        dp.code_dep,
    ]
    assert all("mlops" in d.tags for d in deps)
