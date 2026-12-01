import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from models import evaluation
from models.lightly.evaluate import _load_model
from models.rfdetr.evaluate import _Detector as RFDetector


class DetectionEvaluationTests(unittest.TestCase):
    def test_scores_matching_images_and_keeps_background_false_positives(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            images = dataset / "coco/images/val"
            annotations = dataset / "coco/annotations"
            annotations.mkdir(parents=True)
            filenames = ("nested/train_positive.png", "train_background.png", "train_directory/other.png")
            records = []
            for image_id, filename in enumerate(filenames, start=1):
                path = images / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 16), (image_id, 0, 0)).save(path)
                records.append({"id": image_id, "file_name": filename, "width": 16, "height": 16})
            (annotations / "instances_val.json").write_text(json.dumps({
                "images": records,
                "annotations": [{"id": 1, "image_id": 1, "category_id": 2,
                                 "bbox": [2, 3, 6, 6], "area": 36, "iscrowd": 0}],
                "categories": [{"id": 1, "name": "human"}, {"id": 2, "name": "person"}],
            }))

            class Detector:
                def __init__(self):
                    self.classes = {0: "person", 8: "car"}

                def predict_batch(self, inputs, threshold):
                    return [{
                        "labels": torch.tensor([0, 8]),
                        "bboxes": torch.tensor([[2.0, 3.0, 8.0, 9.0], [2.0, 3.0, 8.0, 9.0]]),
                        "scores": torch.tensor([0.5 if image.getpixel((0, 0))[0] == 1 else 0.9, 0.99]),
                    } for image in inputs]

            with patch("lightly_train.load_model", return_value=Detector()) as load, contextlib.redirect_stdout(io.StringIO()):
                report = evaluation.evaluate("weights.pt", dataset, load_model=_load_model, split="val", prefix="train_",
                                             limit=300, seed=0, batch_size=2, device="cpu")

            load.assert_called_once_with("weights.pt", device=torch.device("cpu"))
            self.assertEqual(report["image_files"], list(filenames[:2]))
            self.assertEqual(report["ground_truth_boxes"], 1)
            self.assertEqual(report["classes_without_evaluable_boxes"], ["human"])
            self.assertAlmostEqual(report["metrics"]["map"], 0.5)
            self.assertAlmostEqual(report["metrics"]["mar_100"], 1.0)
            self.assertAlmostEqual(report["per_class"]["person"]["map"], 0.5)
            point = report["operating_point"]
            self.assertEqual(point["true_positives"], 1)
            self.assertEqual(point["false_positives"], 1)
            self.assertEqual(point["false_negatives"], 0)
            self.assertEqual(point["precision"], 0.5)
            self.assertEqual(point["recall"], 1.0)

    def test_slicing_offsets_boxes_and_suppresses_overlapping_duplicates(self):
        image = Image.new("RGB", (14, 10))
        for x in range(image.width):
            image.putpixel((x, 0), (x, 0, 0))

        def predict(inputs, threshold):
            results = []
            for crop in inputs:
                left = crop.getpixel((0, 0))[0]
                results.append({
                    "labels": torch.tensor([0]),
                    "bboxes": torch.tensor([[6.0 - left, 1.0, 8.0 - left, 3.0]]),
                    "scores": torch.tensor([0.9 if left else 0.7]),
                })
            return results

        model = SimpleNamespace(predict_batch=predict)
        result = evaluation._predict_sliced(model, image, {0: 2}, size=10, batch_size=2)
        self.assertEqual(result["boxes"].tolist(), [[6.0, 1.0, 8.0, 3.0]])
        self.assertEqual(result["labels"].tolist(), [2])
        self.assertAlmostEqual(result["scores"].item(), 0.9)

    def test_rfdetr_uses_category_names_for_sparse_coco_ids(self):
        detection = SimpleNamespace(
            class_id=[1, 90, 0], data={"class_name": ["person", "toothbrush", ""]},
            xyxy=[[1.0, 2.0, 3.0, 4.0]] * 3, confidence=[0.8, 0.5, 0.2],
        )
        model = SimpleNamespace(class_names=["person", "toothbrush"])
        with patch.object(model, "predict", return_value=[detection], create=True) as predict:
            images = [Image.new("RGB", (16, 16))]
            result, = RFDetector(model).predict_batch(images, threshold=0.0)
        predict.assert_called_once_with(images, threshold=0.0, include_source_image=False)
        self.assertEqual(result["labels"].tolist(), [0, 1, -1])


if __name__ == "__main__":
    unittest.main()
