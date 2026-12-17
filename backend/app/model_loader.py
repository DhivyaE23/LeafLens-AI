from dataclasses import dataclass
import os
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("LEAFLENS_MODEL_DIR", PROJECT_ROOT / "models"))


PLANT_CLASSES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
]

MANGO_CLASSES = [
    "mango_Anthracnose",
    "mango_Bacterial Canker",
    "mango_Cutting Weevil",
    "mango_Die Back",
    "mango_Gall Midge",
    "mango_Healthy",
    "mango_Powdery Mildew",
    "mango_Sooty Mould",
]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    description: str
    classes: list[str]
    input_size: int
    checkpoint: Path


MODEL_SPECS = {
    "plant": ModelSpec(
        id="plant",
        name="Plant Disease",
        description="15-class ResNet50 classifier for pepper, potato, and tomato.",
        classes=PLANT_CLASSES,
        input_size=224,
        checkpoint=MODEL_DIR / "plant_resnet50.pth",
    ),
    "mango": ModelSpec(
        id="mango",
        name="Mango Disease",
        description="8-class CNN classifier for mango leaf conditions.",
        classes=MANGO_CLASSES,
        input_size=128,
        checkpoint=MODEL_DIR / "fruit_disease_model.pth",
    ),
}


class MangoCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 8),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = self.features(tensor)
        tensor = torch.flatten(tensor, 1)
        return self.classifier(tensor)


def build_mango_cnn() -> nn.Module:
    return MangoCNN()


def load_model(spec: ModelSpec) -> nn.Module:
    if spec.id == "plant":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(spec.classes))
    else:
        model = build_mango_cnn()

    state_dict = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


_loaded_models: dict[str, nn.Module] = {}


def get_model(model_id: str) -> tuple[ModelSpec, nn.Module]:
    if model_id not in MODEL_SPECS:
        raise KeyError(model_id)
    if model_id not in _loaded_models:
        _loaded_models[model_id] = load_model(MODEL_SPECS[model_id])
    return MODEL_SPECS[model_id], _loaded_models[model_id]


def preprocess(image: Image.Image, spec: ModelSpec) -> torch.Tensor:
    image = image.convert("RGB")
    resize = transforms.Resize((spec.input_size, spec.input_size))
    tensor = transforms.ToTensor()(resize(image))

    if spec.id == "plant":
        tensor = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )(tensor)

    return tensor.unsqueeze(0)


def predict(image: Image.Image, model_id: str, top_k: int = 3) -> dict:
    spec, model = get_model(model_id)
    tensor = preprocess(image, spec)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]

    values, indices = torch.topk(probabilities, k=min(top_k, len(spec.classes)))
    top_predictions = [
        {
            "class_name": spec.classes[index.item()],
            "confidence": round(value.item(), 6),
        }
        for value, index in zip(values, indices)
    ]

    return {
        "model_id": spec.id,
        "model_name": spec.name,
        "predicted_class": top_predictions[0]["class_name"],
        "confidence": top_predictions[0]["confidence"],
        "top_predictions": top_predictions,
    }
