from __future__ import annotations

from ultralytics import YOLO


def train_yolo(
    data_yaml: str,
    model_name: str = "yolo11n-seg.pt",
    epochs: int = 50,
    image_size: int = 1024,
    project_dir: str = "runs/roofscan",
) -> None:
    model = YOLO(model_name)
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=image_size,
        project=project_dir,
        name="roof_tiles",
        task="segment",
        pretrained=True,
        exist_ok=True,
    )
