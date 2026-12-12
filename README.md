# SMS Spam Detection

A Streamlit web app that classifies SMS text as **spam** or **normal (ham)** using a lightweight Naive Bayes classifier.

## Features

- Enter an SMS message and receive an instant prediction
- Displays the estimated spam probability
- Automatically trains and caches the model if `spam_model.pkl` is missing
- Uses the included SMS dataset for training

## Project Structure

```text
sms-spam-detection/
|-- app.py             # Streamlit user interface
|-- model.py           # Custom Naive Bayes classifier
|-- spam_model.pkl     # Saved trained model (created automatically)
|-- dataset/
|   `-- spam.csv       # Training data
`-- README.md
```

## Requirements

- Python 3.9 or later
- Streamlit
- joblib

## Installation

Clone the repository and enter the project directory:

```powershell
git clone <repository-url>
cd sms-spam-detection
```

Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install streamlit joblib
```

## Running the App

Start Streamlit from the project directory:

```powershell
streamlit run app.py
```
or use...
link = "https://vercel.com/rudra-prakash-s-projects/sms-spam-detection"

Open the local URL displayed in the terminal, enter an SMS message, and click **Detect Message**.

## How It Works

The app reads the `v1` and `v2` columns from `dataset/spam.csv`, where:

- `ham` means a normal message
- `spam` means an unwanted or unsolicited message

`SimpleSpamModel` in `model.py` trains a multinomial-style Naive Bayes classifier using word frequencies and Laplace smoothing. On first startup, it trains from the CSV and saves the model as `spam_model.pkl`. Later startups load the saved model directly.

## Retraining the Model

Delete `spam_model.pkl` and restart the app. The application will retrain the model from `dataset/spam.csv` and create a new model file.

## Example

Try entering a message such as:

```text
Congratulations! You have won a cash prize. Claim it now by texting WIN to 12345.
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/.
3. Select **Create app**.
4. Choose `Rudra845/sms-spam-detection`, set the main file to `app.py`, and deploy.

The repository includes `requirements.txt`, so Streamlit will install `streamlit` and `joblib` automatically.

## Deploy on Vercel

Vercel uses the FastAPI entry point in `api/index.py`. Keep `app.py` unchanged for local Streamlit use.

1. Import `Rudra845/sms-spam-detection` in Vercel.
2. Leave the Framework Preset as `Other`.
3. Deploy the repository without setting a custom build command.
