"""PNEUMOFLAG inference. Research prototype only. Not a medical device."""
import argparse
import csv
import hashlib
import os
import time

import torch
from PIL import Image
from torchvision import models, transforms

BANDS = ((0.30, "low"), (0.70, "review"), (1.01, "flag"))


def band_of(p: float) -> str:
    for edge, name in BANDS:
        if p < edge:
            return name
    return "flag"


def load_model(weights: str | None):
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    return model


def preprocess(path: str):
    tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return tf(Image.open(path).convert("L"))


def infer(model, image_path: str, temperature: float = 1.0):
    x = preprocess(image_path).unsqueeze(0)
    with torch.no_grad():
        logit = model(x).squeeze().item()
    raw = torch.sigmoid(torch.tensor(logit / temperature)).item()
    digest = hashlib.sha256(open(image_path, "rb").read()).hexdigest()
    return {"image_sha256": digest, "raw_score": round(raw, 4), "band": band_of(raw)}


def audit(row: dict, path: str = "audit.csv"):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row) + ["ts"])
        if not exists:
            w.writeheader()
        row = dict(row, ts=int(time.time()))
        w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--audit", default="audit.csv")
    a = ap.parse_args()
    result = infer(load_model(a.weights), a.image, a.temperature)
    audit(result, a.audit)
    print(result)
