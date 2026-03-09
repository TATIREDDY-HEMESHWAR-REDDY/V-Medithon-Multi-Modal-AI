# Pain Assessment – Final Build

## What you get
- ✅ **Automated pipeline**: Start backend → trains if needed → live simulation every 10s → logs to MLflow
- ✅ **WebSocket push** to UI (no polling) for live updates
- ✅ **Runs & History**: `/runs` lists all runs. `/runs/{id}` returns **per-step** parameters + predictions
- ✅ **Fancy UI** (Next.js + Tailwind): Live dashboard, Runs list, Step-by-step Run detail

## Run
### Backend
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows (PowerShell) / source .venv/bin/activate (Mac/Linux)
pip install -r backend/requirements.txt
python backend/start_server.py
```
### Frontend
```bash
cd frontend
npm install
npm run dev
```
- UI: http://localhost:3000
- Backend: http://localhost:8000
- WebSocket: ws://localhost:8000/ws/live
- Optional MLflow UI: `mlflow ui --backend-store-uri file:./mlruns --port 5000` → http://localhost:5000
