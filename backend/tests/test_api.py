from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


client = TestClient(app)


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mode": "local"}


def test_models() -> None:
    response = client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    assert [model["id"] for model in models] == ["plant"]
    assert len(models[0]["classes"]) == 15


def test_predict() -> None:
    image = BytesIO()
    Image.new("RGB", (224, 224), "green").save(image, format="PNG")

    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/predict",
            data={"model_id": "plant"},
            files={"file": ("leaf.png", image.getvalue(), "image/png")},
        )
        models_response = test_client.get("/api/models")

    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == "plant"
    plant_model = next(
        model for model in models_response.json()
        if model["id"] == "plant"
    )
    assert body["predicted_class"] in plant_model["classes"]
    assert 0 <= body["confidence"] <= 1
    assert body["quality"] in {"high", "medium", "low"}


def test_predict_rejects_invalid_image() -> None:
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/predict",
            data={"model_id": "plant"},
            files={"file": ("leaf.txt", b"not an image", "text/plain")},
        )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid image file."}
