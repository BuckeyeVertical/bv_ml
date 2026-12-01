"""Evaluate LightlyTrain object detection weights on a filtered COCO split."""

from models.evaluation import main as evaluate


def _load_model(weights, *, device):
    import lightly_train

    return lightly_train.load_model(weights, device=device)


if __name__ == "__main__":
    raise SystemExit(evaluate(
        _load_model, description=__doc__,
        weights_help="LightlyTrain model name or path to a trusted .pt or .ckpt file",
    ))
