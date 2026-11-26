# Rajput Spam Detector — SMS & Email Spam Detection

A local spam and scam detector for SMS and email, with a focus on Pakistani and Roman-Urdu messages. Messages are classified as **spam** or **ham** and the interface shows the model's confidence and the words that influenced thedecision. Everything runs offline on your machine — no API keys, no cloud services.

## Features

- Detects spam in both SMS and email, including Roman-Urdu and local transactional messages
- TF-IDF + Logistic Regression classifier trained on four labelled datasets
- Explainable output: spam probability, confidence, threshold and signed term contributions
- Web dashboard with SMS/Email tabs, drag-and-drop `.txt`/`.eml` files, model info and recent-scan history
- Conversation between the browser and a small FastAPI backend; no external requests at runtime

## Tech stack

| Layer | Tools |
| --- | --- |
| Model | scikit-learn (`TfidfVectorizer`, `LogisticRegression`), joblib |
| Data | pandas, openpyxl |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS and JavaScript (no framework or CDN) |
| Python | 3.10+ |

## Project structure

```text
backend/
├── main.py                         # FastAPI app and API endpoints
├── model.py                        # Text cleaning, model loading and prediction
├── train.py                        # Builds the dataset and trains the model
├── check_samples.py                # Quick check of labelled sample messages
├── requirements.txt
├── setup.bat / run_backend.bat     # Windows helpers
├── data/                           # Training data and sample messages
├── models/                         # Trained pipeline and metrics
└── static/                         # Dashboard HTML, CSS, JS, fonts and logo
```

## Setup

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for full instructions and troubleshooting.

On Windows you can double-click `backend/setup.bat` to create the virtual environment and install the dependencies. Otherwise:

```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

A trained model is already included in `backend/models/`. To train it yourself from the bundled data:

```bat
python train.py
```

## Running the app

```bat
cd backend
python -m uvicorn main:app --reload --port 8001
```

Open <http://127.0.0.1:8001>. API documentation is available at `/docs`.

### API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | GET | Dashboard |
| `/health` | GET | Model status |
| `/predict` | POST | `{"text": "...", "source": "sms" \| "email"}` |
| `/model-info` | GET | Training metrics |

Example:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8001/predict -Method Post `
  -ContentType "application/json" `
  -Body '{"text":"Aap ko Rs. 50,000 ka inaam mila hai. OTP share karein.","source":"sms"}'
```

## Model and training

Text is normalised (HTML, URLs, email addresses and phone numbers are replaced with tokens) before TF-IDF vectorisation with 1–2 grams. A logistic regression classifier is trained at a conservative threshold of `0.60`, so legitimate bankand university notifications are less likely to be flagged. A small rule-based guardrail caps the spam probability whenclear legitimate-notification cues are present and no spam cues are found.

Duplicates are removed before the stratified train/test split, and oversampling of SMS and local-pattern email rows happen**after** the split to avoid leakage.

## Results

| Metric | Value |
| --- | --- |
| Accuracy | 0.8375 |
| Spam precision / recall / F1 | 0.9526 / 0.6887 / 0.7994 |
| Ham precision | 0.7782 |
| Test messages | 806 |
| Training messages (after oversampling) | 6,715 |
| SMS accuracy / email accuracy | 0.9776 / 0.7261 |

The model deliberately misses more spam than it falsely flags as spam, which suits a notification-heavy inbox.

## Data sources

| File | Source |
| --- | --- |
| `pakistan_sms.xlsx` | [Muhafiz-AI](https://github.com/saifkhandev/Muhafiz-AI) (MIT) |
| `roman_urdu_phishing.xlsx` | Ghufran Siddiq, UMT Lahore — [DOI 10.5281/zenodo.21810885](https://doi.org/10.5281/zenodo.21810885) (CC BY 4.0) |
| `enron_spam_data.csv` | Enron-Spam dataset preprocessed by MWiechmann (GPL-3.0) |
| `local_pakistani_emails.csv` | Locally written examples for this project |

## Limitations

- The Roman-Urdu dataset contains repeated templates; exact deduplication does not remove semantically similar messages.
- Enron email is older English-language data, so modern local notifications were added by hand to reduce false positives.
- This is a local demo: there is no authentication, rate limiting or database.
