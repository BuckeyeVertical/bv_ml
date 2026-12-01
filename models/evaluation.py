"""Shared COCO detection evaluation for framework entry points."""

import argparse
import io
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import batched_nms, box_convert, clip_boxes_to_image

_SLICE_OVERLAP = 0.2
_SLICE_NMS_IOU = 0.50


def _sample(dataset: Path, split: str, prefix: str, limit: int, seed: int):
    annotations = dataset / "coco" / "annotations" / f"instances_{split}.json"
    coco = json.loads(annotations.read_text())
    matching = sorted(
        (image for image in coco["images"] if Path(image["file_name"]).name.startswith(prefix)),
        key=lambda image: image["file_name"],
    )
    if not matching:
        raise ValueError(f"No {split} images starting with {prefix!r} in {dataset}")
    images = matching
    if len(matching) > limit:
        images = random.Random(seed).sample(matching, limit)
    image_ids = {image["id"] for image in images}
    targets = defaultdict(list)
    for box in coco["annotations"]:
        if box["image_id"] in image_ids:
            targets[box["image_id"]].append(box)
    return images, targets, coco["categories"], len(matching)


def _target(boxes):
    xywh = torch.tensor([box["bbox"] for box in boxes], dtype=torch.float32).reshape(-1, 4)
    return {
        "boxes": box_convert(xywh, in_fmt="xywh", out_fmt="xyxy"),
        "labels": torch.tensor([box["category_id"] for box in boxes], dtype=torch.int64),
        "iscrowd": torch.tensor([box["iscrowd"] for box in boxes], dtype=torch.int64),
        "area": torch.tensor([box["area"] for box in boxes], dtype=torch.float32),
    }


def _prediction(prediction, class_ids):
    labels = prediction["labels"].cpu()
    remapped = torch.full_like(labels, -1)
    for model_id, category_id in class_ids.items():
        remapped[labels == model_id] = category_id
    keep = remapped >= 0
    return {
        "boxes": prediction["bboxes"].cpu()[keep],
        "scores": prediction["scores"].cpu()[keep],
        "labels": remapped[keep],
    }


def _slice_starts(length: int, size: int) -> list[int]:
    last = max(length - size, 0)
    stride = max(int(size * (1 - _SLICE_OVERLAP)), 1)
    return [*range(0, last, stride), last]


def _predict_sliced(model, image: Image.Image, class_ids, size: int, batch_size: int):
    width, height = image.size
    full_image = (0, 0, width, height)
    regions = [
        (left, top, min(left + size, width), min(top + size, height))
        for top in _slice_starts(height, size)
        for left in _slice_starts(width, size)
    ]
    if len(regions) > 1:
        regions.append(full_image)
    predictions = []
    for offset in range(0, len(regions), batch_size):
        batch = regions[offset:offset + batch_size]
        inputs = [image if region == full_image else image.crop(region) for region in batch]
        for (left, top, right, bottom), raw in zip(batch, model.predict_batch(inputs, threshold=0.0), strict=True):
            prediction = _prediction(raw, class_ids)
            boxes = clip_boxes_to_image(prediction["boxes"], (bottom - top, right - left))
            valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            prediction["boxes"] = boxes + boxes.new_tensor([left, top, left, top])
            predictions.append({key: tensor[valid] for key, tensor in prediction.items()})
    merged = {key: torch.cat([part[key] for part in predictions]) for key in predictions[0]}
    keep = batched_nms(merged["boxes"], merged["scores"], merged["labels"], _SLICE_NMS_IOU)
    return {key: tensor[keep] for key, tensor in merged.items()}


def _confident_detections(prediction, image_id: int, confidence: float) -> list[dict]:
    keep = prediction["scores"] >= confidence
    boxes = box_convert(prediction["boxes"][keep], in_fmt="xyxy", out_fmt="xywh").tolist()
    return [
        {"image_id": image_id, "category_id": label, "bbox": box, "score": score}
        for box, label, score in zip(boxes, prediction["labels"][keep].tolist(), prediction["scores"][keep].tolist())
    ]


def _operating_point(images, targets, categories, detections, confidence, ground_truth_boxes):
    true_positives = false_positives = 0
    if detections:
        ground_truth = COCO()
        ground_truth.dataset = {
            "info": {}, "images": images, "categories": categories,
            "annotations": [box for boxes in targets.values() for box in boxes],
        }
        with redirect_stdout(io.StringIO()):
            ground_truth.createIndex()
            evaluator = COCOeval(ground_truth, ground_truth.loadRes(detections), "bbox")
            evaluator.params.iouThrs = evaluator.params.iouThrs[:1]
            evaluator.params.areaRng = evaluator.params.areaRng[:1]
            evaluator.params.areaRngLbl = ["all"]
            # Count all detections that meet the confidence cutoff here. AP uses COCO's usual cap.
            evaluator.params.maxDets = [len(detections)]
            evaluator.evaluate()
        for match in evaluator.evalImgs:
            if match is not None:
                considered = ~match["dtIgnore"][0]
                matched = match["dtMatches"][0] > 0
                true_positives += int((considered & matched).sum())
                false_positives += int((considered & ~matched).sum())

    accepted = true_positives + false_positives
    return {
        "confidence_threshold": confidence, "iou_threshold": 0.5,
        "precision": true_positives / accepted if accepted else None,
        "recall": true_positives / ground_truth_boxes,
        "f1": 2 * true_positives / (accepted + ground_truth_boxes),
        "true_positives": true_positives, "false_positives": false_positives,
        "false_negatives": ground_truth_boxes - true_positives,
    }


def evaluate(
    weights: str, dataset: Path, *, load_model: Callable, split: str, prefix: str,
    limit: int, seed: int, batch_size: int, device: str, slice_size: int | None = None,
    confidence: float = 0.5,
) -> dict:
    """Run native inference and return COCO metrics and the image sample."""
    images, targets, categories, matching = _sample(dataset, split, prefix, limit, seed)
    counts = Counter(box["category_id"] for boxes in targets.values() for box in boxes if not box["iscrowd"])
    if not counts:
        raise ValueError("No evaluable boxes in the selected images")

    model = load_model(weights, device=torch.device(device))
    model_ids = {name.strip().casefold(): class_id for class_id, name in model.classes.items()}
    scored_categories = {category["id"]: category["name"] for category in categories if counts[category["id"]]}
    missing = [name for name in scored_categories.values() if name.strip().casefold() not in model_ids]
    if missing:
        raise ValueError(f"The model is missing annotated dataset classes: {', '.join(missing)}")
    class_ids = {model_ids[name.strip().casefold()]: category_id for category_id, name in scored_categories.items()}

    image_root = dataset / "coco" / "images" / split
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    confident = []
    print(f"Evaluating {len(images)} of {matching} matching {split} images on {device}", flush=True)
    start = perf_counter()
    for offset in range(0, len(images), batch_size):
        batch = images[offset:offset + batch_size]
        inputs = []
        for record in batch:
            path = image_root / record["file_name"]
            with Image.open(path) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
            if rgb.size != (record["width"], record["height"]):
                raise ValueError(f"Image dimensions differ from COCO annotations: {path}")
            inputs.append(rgb)
        if slice_size is None:
            predictions = [_prediction(raw, class_ids) for raw in model.predict_batch(inputs, threshold=0.0)]
        else:
            predictions = [_predict_sliced(model, image, class_ids, slice_size, batch_size) for image in inputs]
        for record, prediction in zip(batch, predictions, strict=True):
            confident.extend(_confident_detections(prediction, record["id"], confidence))
        metric.update(
            predictions,
            [_target(targets[record["id"]]) for record in batch],
        )
        if slice_size is not None and (offset // batch_size + 1) % 8 == 0:
            print(f"Evaluated {offset + len(batch)}/{len(images)} images", flush=True)
    elapsed = perf_counter() - start

    scores = metric.compute()
    metrics = {}
    for name in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large", "mar_1", "mar_10", "mar_100"):
        value = scores[name].item()
        metrics[name] = value if value >= 0 else None
    class_scores = zip(*(scores[name].reshape(-1).tolist() for name in ("classes", "map_per_class", "mar_100_per_class")))
    per_class = {
        scored_categories[category_id]: {"map": ap, "mar_100": ar, "boxes": counts[category_id]}
        for category_id, ap, ar in class_scores if category_id in scored_categories
    }

    return {
        "weights": weights, "dataset": str(dataset), "split": split, "prefix": prefix,
        "limit": limit, "seed": seed, "batch_size": batch_size, "device": device,
        "matching_images": matching, "evaluated_images": len(images), "ground_truth_boxes": counts.total(),
        "classes_without_evaluable_boxes": [category["name"] for category in categories if not counts[category["id"]]],
        "metrics": metrics, "per_class": per_class, "evaluation_seconds": elapsed,
        "slicing": {"size": slice_size, "overlap": _SLICE_OVERLAP, "nms_iou": _SLICE_NMS_IOU, "full_image": True}
        if slice_size is not None else None,
        "operating_point": _operating_point(images, targets, categories, confident, confidence, counts.total()),
        "image_files": [image["file_name"] for image in images],
    }


def main(load_model: Callable, *, description: str, weights_help: str, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--weights", required=True, help=weights_help)
    parser.add_argument("--dataset", required=True, type=Path, help="Prepared dataset version directory")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--prefix", default="train_", help="Match this prefix against image filenames")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda or cpu")
    parser.add_argument("--slice-size", type=int, help="Run on square tiles of this size in pixels plus the full image")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence cutoff for precision, recall, and F1")
    parser.add_argument("--output", type=Path, help="Save a JSON report including the evaluated image filenames")
    args = parser.parse_args(argv)
    if args.limit < 1 or args.batch_size < 1:
        parser.error("--limit and --batch-size must be at least 1")
    if args.slice_size is not None and args.slice_size < 1:
        parser.error("--slice-size must be at least 1")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    try:
        report = evaluate(
            args.weights, args.dataset.resolve(strict=True), load_model=load_model, split=args.split, prefix=args.prefix,
            limit=args.limit, seed=args.seed, batch_size=args.batch_size, device=args.device,
            slice_size=args.slice_size, confidence=args.confidence,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items() if key != "image_files"}, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    return 0
