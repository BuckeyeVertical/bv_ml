"""Evaluate RF-DETR 2XLarge object detection weights on a filtered COCO split."""

from pathlib import Path

import torch

from models.evaluation import main as evaluate


class _Detector:
    def __init__(self, model):
        self.model = model
        self.classes = dict(enumerate(model.class_names))
        self.class_ids = {name: class_id for class_id, name in self.classes.items()}

    def predict_batch(self, images, threshold):
        detections = self.model.predict(images, threshold=threshold, include_source_image=False)
        return [{
            "labels": torch.tensor([self.class_ids.get(name, -1) for name in record.data["class_name"]], dtype=torch.int64),
            "bboxes": torch.as_tensor(record.xyxy),
            "scores": torch.as_tensor(record.confidence),
        } for record in detections]


def _load_model(weights: str, *, device: torch.device) -> _Detector:
    try:
        from rfdetr import RFDETR2XLarge
    except ImportError as error:
        raise RuntimeError('RF-DETR 2XLarge requires the optional rfdetr[plus] package') from error

    if weights == "rfdetr-2xlarge":
        model = RFDETR2XLarge(device=str(device))
    else:
        checkpoint = Path(weights).resolve(strict=True)
        model = RFDETR2XLarge(device=str(device), pretrain_weights=str(checkpoint))
    return _Detector(model)


if __name__ == "__main__":
    raise SystemExit(evaluate(
        _load_model, description=__doc__,
        weights_help="rfdetr-2xlarge for the pretrained checkpoint or a local 2XLarge .pth file",
    ))
