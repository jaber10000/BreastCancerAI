# BreastCancerAI — Render Frontend

This folder contains the original Flask-rendered user interface. The HTML, CSS, and JavaScript are preserved. The Flask app forwards `/api/*` requests to the Hugging Face inference Space.

## Render setup
- Root Directory: `frontend`
- Build Command: `pip install -r requirements.txt`
- Start Command: `gunicorn --workers 2 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT app:app`
- Environment Variable: `AI_BACKEND_URL=https://YOUR-SPACE-NAME.hf.space`

Do not upload model files to the Render frontend service.
