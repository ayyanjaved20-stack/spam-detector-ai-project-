# How to run Rajput Spam Detector

This project runs completely on your own computer. There are no API keys, no cloud services and no external calls while it is running.

## Requirements

| Requirement | Notes |
| --- | --- |
| Python 3.10 or newer | Python 3.14 was used while building it. Check with `python --version` or `py -3 --version`. |
| pip | Comes with Python. Needed once to install the packages. |
| Internet connection | Only needed for the first `pip install`. After that the app is offline. |
| About 1 GB free disk space | For the virtual environment and the included datasets. |

The repository already contains the trained model and all four datasets, so you do **not** need to download anything else.

The Python packages are listed in `backend/requirements.txt`: `fastapi`, `uvicorn`, `pydantic`, `scikit-learn`, `pandas`, `openpyxl`, `joblib` and `numpy`.

## 1. Get the project

Either clone your GitHub repository:

```bat
git clone <your-repository-url>
cd "AI PROJECT FINAL"
```

or download the repository as a ZIP from GitHub and extract it, then open the extracted folder.

## 2. Create the virtual environment

### Windows (recommended: use the helper)

Double-click `backend\setup.bat`. It creates `backend\.venv` and installs the requirements.

If `setup.bat` prints `python download_data.py` at the end, **ignore that line** — the data is already included in the repo.

### Windows (manual)

Open Command Prompt or PowerShell in the `backend` folder:

```bat
cd backend
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If the `py` launcher does not work on your machine, replace `py -3` with the full path to your Python installation, for example:

```bat
C:\anaconda\python.exe -m venv .venv
```

### macOS / Linux

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You should activate the virtual environment in every new terminal before running the project.

## 3. Start the app

From the `backend` folder, with the virtual environment active:

```bat
python -m uvicorn main:app --reload --port 8001
```

Then open **<http://127.0.0.1:8001>** in your browser.

On Windows you can also double-click `run_backend.bat`, which starts the app on port **8000** instead.

Useful pages:

- Dashboard: `http://127.0.0.1:8001/`
- API docs: `http://127.0.0.1:8001/docs`
- Health check: `http://127.0.0.1:8001/health`
- Model metrics: `http://127.0.0.1:8001/model-info`

## 4. Try a prediction

PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8001/predict -Method Post `
  -ContentType "application/json" `
  -Body '{"text":"Aap ko Rs. 50,000 ka inaam mila hai. OTP share karein.","source":"sms"}'
```

Command Prompt / macOS / Linux:

```bash
curl -X POST http://127.0.0.1:8001/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Congratulations, you won a prize. Share your OTP now.\",\"source\":\"email\"}"
```

On macOS/Linux use `\` instead of `^` at the end of each line.

The `source` field must be either `sms` or `email`.

## 5. Optional: retrain the model

A trained model is already included. To train it yourself from the bundled data:

```bat
python train.py
```

This overwrites `backend\models\spam_model.joblib` and `backend\models\metrics.json`. After retraining, **restart the server**, because the old model stays cached in memory.

To test the labelled sample messages:

```bat
python check_samples.py
```

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `python` is not recognised | Activate the virtual environment first, or use `py -3` / the full Python path. |
| `pip` cannot find packages | Check your internet connection and run `pip install -r requirements.txt` again. |
| Port 8000 or 8001 is already in use | Use another port, e.g. `--port 8002`, and open that port in the browser. |
| `/health` says `model_ready: false` | Run `python train.py` from the `backend` folder. |
| The page looks old after retraining | Stop and restart `uvicorn`; the model is cached until restart. |
| A scikit-learn version warning appears when loading the model | Run `python train.py` to regenerate the model with your installed version. |
| `setup.bat` mentions `download_data.py` | Ignore it. That script is not part of this repo because the datasets are already included. |

The `.bat` files are Windows-only. On macOS/Linux, use the terminal commands shown above.
