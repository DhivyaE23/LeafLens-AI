from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from .database import add_prediction, initialize_database, list_predictions
from .model_loader import MODEL_SPECS, predict


MAX_IMAGE_SIZE = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="LeafLens AI",
    description="Local-first plant and mango disease classification API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "mode": "local"}


@app.get("/api/models")
def models() -> list[dict]:
    return [
        {
            "id": spec.id,
            "name": spec.name,
            "description": spec.description,
            "classes": spec.classes,
        }
        for spec in MODEL_SPECS.values()
    ]


@app.post("/api/predict")
async def classify(
    file: UploadFile = File(...),
    model_id: str = Form("plant"),
) -> dict:
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=400, detail="Unknown model ID.")

    content = await file.read(MAX_IMAGE_SIZE + 1)
    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="Invalid image file.") from error

    try:
        result = predict(image, model_id)
    except (KeyError, RuntimeError, OSError) as error:
        raise HTTPException(
            status_code=500,
            detail="Model inference failed.",
        ) from error

    add_prediction(
        model_id=result["model_id"],
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        top_predictions=result["top_predictions"],
    )
    return result


@app.get("/api/history")
def history(limit: int = 20) -> list[dict]:
    return list_predictions(limit=min(max(limit, 1), 100))
