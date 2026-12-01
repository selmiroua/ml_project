import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
TIMEOUT = 5

st.set_page_config(page_title="Prédiction du churn", page_icon="📊")


def check_api():
    """Retourne 'ok', 'no_model' ou 'down' (timeout court pour ne pas bloquer)."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code != 200:
            return "down"
        return "ok" if response.json().get("model_loaded") else "no_model"
    except (requests.RequestException, ValueError):
        return "down"


def show_validation_errors(response):
    """Affiche les champs refusés par l'API (code 422)."""
    st.error("Les données ont été refusées par l'API (erreur 422).")
    try:
        details = response.json().get("detail", [])
        for item in details:
            champ = item.get("loc", ["?"])[-1]
            st.write(f"- **{champ}** : {item.get('msg', 'valeur invalide')}")
    except (ValueError, AttributeError):
        st.write("Détails indisponibles.")


def show_response(response):
    """Traduit la réponse de l'API en message compréhensible."""
    if response.status_code == 200:
        prediction = response.json().get("prediction")
        if prediction == 1:
            st.warning("⚠️ Départ probable du client (risque de churn).")
        else:
            st.success("✅ Le client devrait rester fidèle.")
        st.metric("Prédiction brute du modèle", prediction)
    elif response.status_code == 422:
        show_validation_errors(response)
    elif response.status_code == 500:
        st.error("Erreur interne de l'API (erreur 500). Consultez uvicorn.log.")
    else:
        st.error(f"Réponse inattendue de l'API (code {response.status_code}).")


# ---------- Barre latérale : état de l'API ----------
with st.sidebar:
    st.header("État de l'API")
    status = check_api()
    if status == "ok":
        st.success("🟢 API en ligne, modèle chargé")
    elif status == "no_model":
        st.warning("🟠 API en ligne, modèle non chargé")
    else:
        st.error("🔴 API injoignable")
    st.caption(f"Adresse : {API_URL}")
    st.button("Rafraîchir")

# ---------- Page principale ----------
st.title("📊 Prédiction du départ d'un client")
st.write(
    "Renseignez les caractéristiques du client puis cliquez sur « Prédire ». "
    "La prédiction est calculée par l'API FastAPI."
)

with st.form("churn_form"):
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input("Score de crédit", 300, 900, 650)
        age = st.number_input("Âge", 18, 100, 40)
        tenure = st.number_input("Ancienneté (années)", 0, 10, 5)
        num_products = st.number_input("Nombre de produits", 1, 4, 2)
    with col2:
        balance = st.number_input(
            "Solde du compte", min_value=0.0, value=60000.0, step=1000.0
        )
        salary = st.number_input(
            "Salaire estimé", min_value=0.0, value=50000.0, step=1000.0
        )
        gender = st.selectbox(
            "Genre",
            ["Female", "Male"],
            index=1,
            format_func={"Female": "Femme", "Male": "Homme"}.get,
        )
        has_card = st.selectbox("Carte de crédit", ["Oui", "Non"])
        is_active = st.selectbox("Membre actif", ["Oui", "Non"])
    submitted = st.form_submit_button("Prédire")

if submitted:
    payload = {
        "CreditScore": int(credit_score),
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_products),
        "HasCrCard": 1 if has_card == "Oui" else 0,
        "IsActiveMember": 1 if is_active == "Oui" else 0,
        "EstimatedSalary": float(salary),
    }
    try:
        with st.spinner("Prédiction en cours..."):
            api_response = requests.post(
                f"{API_URL}/predict", json=payload, timeout=TIMEOUT
            )
    except requests.Timeout:
        st.error("L'API met trop de temps à répondre. Réessayez dans un instant.")
    except requests.ConnectionError:
        st.error(
            "Impossible de joindre l'API. Vérifiez qu'elle est démarrée "
            f"sur {API_URL}."
        )
    except requests.RequestException:
        st.error("Erreur de communication avec l'API.")
    else:
        show_response(api_response)
