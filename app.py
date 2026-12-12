
import streamlit as st
import joblib
from pathlib import Path
import csv

from model import SimpleSpamModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "spam.csv"


@st.cache_resource
def load_or_train_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Missing model and training dataset. Expected files:\n"
            f"- {MODEL_PATH}\n- {DATASET_PATH}"
        )

    messages = []
    labels = []
    with DATASET_PATH.open("r", encoding="latin-1", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            label = str(row.get("v1", "")).strip().lower()
            message = str(row.get("v2", "")).strip()
            if label in {"ham", "spam"} and message:
                labels.append(1 if label == "spam" else 0)
                messages.append(message)

    if not messages:
        raise ValueError("The training dataset contains no usable SMS records.")

    model = SimpleSpamModel()
    model.fit(messages, labels)
    joblib.dump(model, MODEL_PATH)
    return model


try:
    model = load_or_train_model()
except Exception as error:
    st.error(f"Could not load or train the SMS spam model: {error}")
    st.stop()

st.set_page_config(page_title="SMS Spam Detector")

st.title("SMS Spam Detection System")
st.write("Check whether your SMS message is Spam or Normal.")

message = st.text_area("Enter your SMS message:")

if st.button("Detect Message"):
    if message.strip():
        prediction = model.predict([message])[0]
        probability = model.predict_proba([message])[0][1]

        if prediction == 1:
            st.error("Warning! This message is SPAM.")
        else:
            st.success("This is a NORMAL message.")

        st.write(
            f"Spam Probability: {probability * 100:.2f}%"
        )
    else:
        st.warning("Please enter an SMS message.")
