from html import escape
from pathlib import Path
from typing import Optional

import joblib
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse

from model import SimpleSpamModel


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "spam_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "spam.csv"

app = FastAPI(title="SMS Spam Detector")


@app.on_event("startup")
def load_model():
    if not MODEL_PATH.exists():
        import csv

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

        model = SimpleSpamModel().fit(messages, labels)
        joblib.dump(model, MODEL_PATH)
        app.state.model = model
    else:
        app.state.model = joblib.load(MODEL_PATH)


def page(result: Optional[str] = None) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SMS Spam Detector</title>
  <style>
    body {{ font-family: Arial, sans-serif; background: #f5f7fb; margin: 0; }}
    main {{ max-width: 680px; margin: 48px auto; background: white;
            border-radius: 12px; padding: 28px; box-shadow: 0 4px 18px #0001; }}
    h1 {{ margin-top: 0; color: #20243a; }}
    textarea {{ width: 100%; min-height: 140px; box-sizing: border-box;
                padding: 12px; font-size: 16px; border-radius: 8px; border: 1px solid #bbb; }}
    button {{ margin-top: 12px; padding: 10px 18px; font-size: 16px;
              color: white; background: #5b5bd6; border: 0; border-radius: 8px; cursor: pointer; }}
    .result {{ margin-top: 18px; padding: 14px; border-radius: 8px; background: #eef1ff; }}
  </style>
</head>
<body>
  <main>
    <h1>SMS Spam Detection System</h1>
    <p>Check whether your SMS message is spam or normal.</p>
    <form method="post" action="/">
      <label for="message">Enter your SMS message</label>
      <textarea id="message" name="message" required></textarea>
      <button type="submit">Detect message</button>
    </form>
    {result or ""}
  </main>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return page()


@app.post("/", response_class=HTMLResponse)
def detect(message: str = Form(...)):
    message = message.strip()
    if not message:
        return page('<div class="result">Please enter an SMS message.</div>')

    prediction = app.state.model.predict([message])[0]
    probability = app.state.model.predict_proba([message])[0][1]
    label = "SPAM" if prediction == 1 else "NORMAL"
    safe_message = escape(message)
    return page(
        f'<div class="result"><strong>{label}</strong><br>'
        f'Spam probability: {probability * 100:.2f}%<br>'
        f'Message: {safe_message}</div>'
    )
