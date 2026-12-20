"""Text-prompted detectors (Grounding DINO, OWLv2), with optional tiling.

Every detector returns, per image, a dict of numpy arrays:
  boxes  (N, 4) float32, x0 y0 x1 y1 in pixels of the image passed in
  scores (N,)   float32
  labels (N,)   int64, index into aqt.CLASSES
"""

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms, nms

from aqt import CLASSES


def _empty():
    return {
        "boxes": np.zeros((0, 4), np.float32),
        "scores": np.zeros((0,), np.float32),
        "labels": np.zeros((0,), np.int64),
    }


class GroundingDino:
    name = "gdino"
    model_id = "IDEA-Research/grounding-dino-base"
    batch_size = 4

    def __init__(self, prompts=None, separate=False, device="cuda", threshold=0.15, text_threshold=0.15):
        """prompts[k] is the text for class k. With separate=True each class is
        detected in its own pass, so classes do not compete for a box."""
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.prompts = list(prompts or CLASSES)
        self.separate = separate
        self.threshold = threshold
        self.text_threshold = text_threshold
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(device).eval()

    def settings(self):
        return {"model": self.model_id, "prompts": self.prompts, "separate": self.separate,
                "threshold": self.threshold, "text_threshold": self.text_threshold}

    def _run(self, images, text):
        post_all = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i:i + self.batch_size]
            inputs = self.processor(
                images=[Image.fromarray(im) for im in batch],
                text=[text] * len(batch), return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            post_all += self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids,
                threshold=self.threshold, text_threshold=self.text_threshold,
                target_sizes=[im.shape[:2] for im in batch],
            )
        return post_all

    @torch.inference_mode()
    def __call__(self, images):
        if self.separate:
            results = [[] for _ in images]
            for k, prompt in enumerate(self.prompts):
                for n, res in enumerate(self._run(images, f"{prompt}.")):
                    results[n].append({
                        "boxes": res["boxes"].float().cpu().numpy(),
                        "scores": res["scores"].float().cpu().numpy(),
                        "labels": np.full(len(res["boxes"]), k, np.int64),
                    })
            return [{key: np.concatenate([r[key] for r in rs]) for key in ("boxes", "scores", "labels")}
                    for rs in results]
        results = []
        for res in self._run(images, " ".join(f"{p}." for p in self.prompts)):
            # A box can come back with a merged or partial phrase; keep only
            # boxes whose phrase points at exactly one class.
            keep, labels = [], []
            for j, name in enumerate(res["text_labels"]):
                words = set(str(name).split())
                hits = [k for k, p in enumerate(self.prompts) if words and words <= set(p.split())]
                if len(hits) == 1:
                    keep.append(j)
                    labels.append(hits[0])
            results.append({
                "boxes": res["boxes"][keep].float().cpu().numpy(),
                "scores": res["scores"][keep].float().cpu().numpy(),
                "labels": np.array(labels, np.int64),
            })
        return results


class Owlv2:
    name = "owlv2"
    model_id = "google/owlv2-large-patch14-ensemble"
    batch_size = 2

    def __init__(self, prompts=None, separate=False, device="cuda", threshold=0.08):
        """prompts[k] is the text for class k. OWLv2 scores each prompt
        independently, so `separate` changes nothing and is accepted only to
        match GroundingDino."""
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = device
        self.prompts = list(prompts or CLASSES)
        self.threshold = threshold
        self.processor = Owlv2Processor.from_pretrained(self.model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(self.model_id).to(device).eval()
        self.texts = [f"a photo of a {p}" for p in self.prompts]

    def settings(self):
        return {"model": self.model_id, "texts": self.texts, "threshold": self.threshold}

    @torch.inference_mode()
    def __call__(self, images):
        results = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i:i + self.batch_size]
            inputs = self.processor(
                text=[self.texts] * len(batch),
                images=[Image.fromarray(im) for im in batch], return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            # OWLv2 pads each image to a square before resizing, so boxes come
            # back relative to that square: scale by the longer side.
            post = self.processor.post_process_grounded_object_detection(
                outputs, threshold=self.threshold,
                target_sizes=[(max(im.shape[:2]),) * 2 for im in batch],
            )
            for res in post:
                results.append({
                    "boxes": res["boxes"].float().cpu().numpy(),
                    "scores": res["scores"].float().cpu().numpy(),
                    "labels": res["labels"].cpu().numpy().astype(np.int64),
                })
        return results


DETECTORS = {"gdino": GroundingDino, "owlv2": Owlv2}


def tile_grid(width, height, n, overlap=0.2):
    """Return n x n overlapping tiles as (x0, y0, x1, y1), covering the image."""
    if n == 1:
        return [(0, 0, width, height)]
    tw = int(round(width / (n - (n - 1) * overlap)))
    th = int(round(height / (n - (n - 1) * overlap)))
    xs = [int(round(i * (width - tw) / (n - 1))) for i in range(n)]
    ys = [int(round(i * (height - th) / (n - 1))) for i in range(n)]
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def detect_tiled(detector, image, n=1, overlap=0.2, max_area_frac=0.05, nms_iou=0.5, cross_class_iou=0.6,
                 class_of=None):
    """Run detector on an n x n grid of tiles and merge into full-image detections.

    Dropped: boxes larger than max_area_frac of the full image (an animal is
    never that large; these are scene-level boxes), and boxes cut by an inner
    tile edge (the overlapping neighbour tile sees that animal whole).

    class_of maps the detector's prompt index to a class index, for prompt
    sets with several texts per class.
    """
    height, width = image.shape[:2]
    tiles = tile_grid(width, height, n, overlap)
    per_tile = detector([image[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles])
    boxes, scores, labels = [], [], []
    for (x0, y0, x1, y1), det in zip(tiles, per_tile):
        b = det["boxes"]
        if len(b) == 0:
            continue
        edge = 2.0
        cut = np.zeros(len(b), bool)
        if x0 > 0:
            cut |= b[:, 0] <= edge
        if y0 > 0:
            cut |= b[:, 1] <= edge
        if x1 < width:
            cut |= b[:, 2] >= (x1 - x0) - edge
        if y1 < height:
            cut |= b[:, 3] >= (y1 - y0) - edge
        b = b + np.array([x0, y0, x0, y0], np.float32)
        boxes.append(b[~cut])
        scores.append(det["scores"][~cut])
        labels.append(det["labels"][~cut])
    if not boxes:
        return _empty()
    boxes, scores, labels = np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels)
    if class_of is not None:
        labels = np.asarray(class_of)[labels]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    ok = (area > 0) & (area <= max_area_frac * width * height)
    boxes, scores, labels = boxes[ok], scores[ok], labels[ok]
    if len(boxes) == 0:
        return _empty()
    keep = batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores),
                       torch.from_numpy(labels), nms_iou).numpy()
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    # One animal can be claimed by two classes; keep the more confident claim.
    keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), cross_class_iou).numpy()
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
