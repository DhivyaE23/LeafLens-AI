# LeafLens AI

LeafLens AI is a local-first full-stack plant disease classifier built from the
trained checkpoints in this repository. It supports:

- 15-class pepper, potato, and tomato disease classification
- Local CPU inference with no external AI API or usage limit
- SQLite prediction history
- React frontend and FastAPI backend

## Run locally

### Backend

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn app.main:app --app-dir backend --reload
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The backend runs at `http://localhost:8000`.

## Model files

The checkpoints are stored in `models/`:

- `plant_resnet50.pth` — ResNet50, 15 output classes
The app loads model weights on the first request and keeps them in memory.

The fruit checkpoint is retained for research but is not exposed by the app
because the repository does not contain matching training/evaluation evidence.

## Accuracy notice

Predictions are informational. Confirm important agricultural decisions with a
qualified plant-health professional.
