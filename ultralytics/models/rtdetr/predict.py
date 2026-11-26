# Ultralytics YOLO 🚀, AGPL-3.0 license

from pathlib import Path

import numpy as np
import torch

from ultralytics.data.augment import LetterBox
from ultralytics.data.loaders import SourceTypes
from ultralytics.data.rgbt import pair_rgb_tir, read_rgb_tir
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops


class _RGBTPredictionSource:
    """Read aligned RGB and thermal images one pair at a time."""

    bs = 1
    mode = 'image'
    source_type = SourceTypes()

    def __init__(self, source, source_tir):
        self.pairs = pair_rgb_tir(source, source_tir)
        rgb_source = Path(source).resolve()
        self.rgb_root = rgb_source if rgb_source.is_dir() else None

    def __len__(self):
        return len(self.pairs)

    def __iter__(self):
        for rgb_path, tir_path in self.pairs:
            rgb, tir = read_rgb_tir(rgb_path, tir_path)
            image = np.concatenate((rgb, tir[..., None]), axis=-1)
            yield [str(rgb_path)], [image], None, f'image {rgb_path}: '


class RTDETRPredictor(BasePredictor):
    """Predict bounding boxes and class confidence scores with ACT-Net."""

    def load_source(self, source):
        """Load a paired source or a tensor with the model's channel count."""
        source_tir = getattr(self.args, 'source_tir', None)
        if source_tir is not None:
            if self.model.channels != 4:
                raise ValueError('source_tir requires an RGB-T ACT-Net model.')
            return _RGBTPredictionSource(source, source_tir)
        if isinstance(source, torch.Tensor):
            if source.ndim in (3, 4) and source.shape[-3] != self.model.channels:
                raise ValueError(f'Expected {self.model.channels} input channels, got {source.shape[-3]}.')
            if self.model.channels == 4 and source.dtype == torch.uint8:
                source = source.float().div(255)
        elif self.model.channels == 4:
            raise ValueError('Provide source_tir with RGB source, or a BCHW tensor in RGB,TIR channel order.')
        return super().load_source(source)

    def output_path(self, path):
        """Preserve RGB subdirectories when saving paired predictions."""
        if isinstance(self.dataset, _RGBTPredictionSource) and self.dataset.rgb_root is not None:
            return path.relative_to(self.dataset.rgb_root)
        return super().output_path(path)

    def postprocess(self, preds, img, orig_imgs):
        """
        Postprocess the raw predictions from the model to generate bounding boxes and confidence scores.

        The method filters detections based on confidence and class if specified in `self.args`.

        Args:
            preds (torch.Tensor): Raw predictions from the model.
            img (torch.Tensor): Processed input images.
            orig_imgs (list or torch.Tensor): Original, unprocessed images.

        Returns:
            (list[Results]): A list of Results objects containing the post-processed bounding boxes, confidence scores,
                and class labels.
        """
        preds = preds[0] if isinstance(preds, (list, tuple)) else preds
        bboxes, scores = preds.split((4, preds.shape[-1] - 4), dim=-1)

        if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
            if self.model.channels == 4:
                orig_imgs = orig_imgs[:, :3].flip(1)  # RGB to BGR for rendering
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        results = []
        for i, bbox in enumerate(bboxes):  # (300, 4)
            bbox = ops.xywh2xyxy(bbox)
            score, cls = scores[i].max(-1, keepdim=True)  # (300, 1)
            idx = score.squeeze(-1) > self.args.conf  # (300, )
            if self.args.classes is not None:
                idx = (cls == torch.tensor(self.args.classes, device=cls.device)).any(1) & idx
            pred = torch.cat([bbox, score, cls], dim=-1)[idx]  # filter
            orig_img = orig_imgs[i]
            if self.model.channels == 4:
                orig_img = np.ascontiguousarray(orig_img[..., :3])
            oh, ow = orig_img.shape[:2]
            pred[..., [0, 2]] *= ow
            pred[..., [1, 3]] *= oh
            img_path = self.batch[0][i]
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred))
        return results

    def pre_transform(self, im):
        """
        Pre-transforms the input images before feeding them into the model for inference. The input images are
        letterboxed to ensure a square aspect ratio and scale-filled. The size must be square(640) and scaleFilled.

        Args:
            im (list[np.ndarray] |torch.Tensor): Input images of shape (N,3,h,w) for tensor, [(h,w,3) x N] for list.

        Returns:
            (list): List of pre-transformed images ready for model inference.
        """
        letterbox = LetterBox(self.imgsz, auto=False, scaleFill=True)
        return [letterbox(image=x) for x in im]
