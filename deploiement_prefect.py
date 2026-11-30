from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    predict_flow,
    code_flow,
    install_flow,
    clean_flow,
)

TZ = "Africa/Tunis"

# Pipeline complet : chaque nuit à 2 h (heure de Tunis)
all_dep = all_flow.to_deployment(
    name="ml-pipeline-all",
    schedule=Cron("0 2 * * *", timezone=TZ),
    tags=["full-pipeline", "mlops"],
)

# Réentraînement : chaque lundi à 3 h
train_dep = train_flow.to_deployment(
    name="ml-pipeline-train",
    schedule=Cron("0 3 * * 1", timezone=TZ),
    tags=["training", "mlops"],
)

# Prédiction : toutes les heures
predict_dep = predict_flow.to_deployment(
    name="ml-pipeline-predict",
    schedule=Cron("0 * * * *", timezone=TZ),
    tags=["prediction", "mlops"],
)

# Lancement manuel uniquement (bouton "Run" ou prefect deployment run)
evaluate_dep = evaluate_flow.to_deployment(
    name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
)
install_dep = install_flow.to_deployment(
    name="ml-pipeline-install", tags=["setup", "mlops"]
)
clean_dep = clean_flow.to_deployment(
    name="ml-pipeline-clean", tags=["maintenance", "mlops"]
)

# Vérification du code : lancement manuel
code_dep = code_flow.to_deployment(
    name="ml-pipeline-code", tags=["code-quality", "mlops"]
)

if __name__ == "__main__":
    serve(
        all_dep,
        train_dep,
        predict_dep,
        evaluate_dep,
        install_dep,
        clean_dep,
        code_dep,
    )
