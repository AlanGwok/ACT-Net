# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Results and bounding boxes for ACT-Net inference.

Usage: See https://docs.ultralytics.com/modes/predict/
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import SimpleClass, ops
from ultralytics.utils.plotting import Annotator, colors, save_one_box


class BaseTensor(SimpleClass):
    """Base tensor class with additional methods for easy manipulation and device handling."""

    def __init__(self, data, orig_shape) -> None:
        """
        Initialize BaseTensor with data and original shape.

        Args:
            data (torch.Tensor | np.ndarray): Detection predictions.
            orig_shape (tuple): Original shape of image.
        """
        assert isinstance(data, (torch.Tensor, np.ndarray))
        self.data = data
        self.orig_shape = orig_shape

    @property
    def shape(self):
        """Return the shape of the data tensor."""
        return self.data.shape

    def cpu(self):
        """Return a copy of the tensor on CPU memory."""
        return self if isinstance(self.data, np.ndarray) else self.__class__(self.data.cpu(), self.orig_shape)

    def numpy(self):
        """Return a copy of the tensor as a numpy array."""
        return self if isinstance(self.data, np.ndarray) else self.__class__(self.data.numpy(), self.orig_shape)

    def cuda(self):
        """Return a copy of the tensor on GPU memory."""
        return self.__class__(torch.as_tensor(self.data).cuda(), self.orig_shape)

    def to(self, *args, **kwargs):
        """Return a copy of the tensor with the specified device and dtype."""
        return self.__class__(torch.as_tensor(self.data).to(*args, **kwargs), self.orig_shape)

    def __len__(self):  # override len(results)
        """Return the length of the data tensor."""
        return len(self.data)

    def __getitem__(self, idx):
        """Return a BaseTensor with the specified index of the data tensor."""
        return self.__class__(self.data[idx], self.orig_shape)


class Results(SimpleClass):
    """Bounding-box predictions for one ACT-Net input image."""

    def __init__(self, orig_img, path, names, boxes=None):
        self.orig_img = orig_img
        self.orig_shape = orig_img.shape[:2]
        self.boxes = Boxes(boxes, self.orig_shape) if boxes is not None else None
        self.speed = {'preprocess': None, 'inference': None, 'postprocess': None}
        self.names = names
        self.path = path
        self.save_dir = None

    def __getitem__(self, idx):
        return self._apply('__getitem__', idx)

    def __len__(self):
        return len(self.boxes) if self.boxes is not None else 0

    def update(self, boxes=None):
        """Update detections, clipping coordinates to the image bounds."""
        if boxes is not None:
            self.boxes = Boxes(ops.clip_boxes(boxes, self.orig_shape), self.orig_shape)

    def _apply(self, fn, *args, **kwargs):
        result = self.new()
        if self.boxes is not None:
            result.boxes = getattr(self.boxes, fn)(*args, **kwargs)
        return result

    def cpu(self):
        return self._apply('cpu')

    def numpy(self):
        return self._apply('numpy')

    def cuda(self):
        return self._apply('cuda')

    def to(self, *args, **kwargs):
        return self._apply('to', *args, **kwargs)

    def new(self):
        """Return an empty result with the same image, path, and names."""
        return Results(orig_img=self.orig_img, path=self.path, names=self.names)

    def plot(self, conf=True, line_width=None, font_size=None, font='Arial.ttf', pil=False, img=None,
             labels=True, boxes=True):
        """Draw detection boxes on a copy of the image."""
        if img is None and isinstance(self.orig_img, torch.Tensor):
            img = (self.orig_img[0].detach().permute(1, 2, 0).contiguous() * 255).to(torch.uint8).cpu().numpy()
        annotator = Annotator(deepcopy(self.orig_img if img is None else img),
                              line_width, font_size, font, pil, example=self.names)
        if boxes and self.boxes is not None:
            for detection in reversed(self.boxes):
                class_id = int(detection.cls)
                label = self.names[class_id] if labels else None
                if labels and conf:
                    label = f'{label} {float(detection.conf):.2f}'
                annotator.box_label(detection.xyxy.squeeze(), label, color=colors(class_id, True))
        return annotator.result()

    def verbose(self):
        """Format detection counts for the prediction log."""
        if len(self) == 0:
            return '(no detections), '
        classes, counts = np.unique(self.boxes.cpu().cls.tolist(), return_counts=True)
        return ''.join(f"{n} {self.names[int(c)]}{'s' * (n > 1)}, " for c, n in zip(classes, counts))

    def save_txt(self, txt_file, save_conf=False):
        """Append normalized detections to a YOLO-format text file."""
        if len(self) == 0:
            return
        lines = []
        for detection in self.boxes:
            fields = (int(detection.cls), *detection.xywhn.reshape(-1))
            if save_conf:
                fields += (float(detection.conf),)
            lines.append(' '.join(f'{value:g}' for value in fields))
        path = Path(txt_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            stream.writelines(line + '\n' for line in lines)

    def save_crop(self, save_dir, file_name=Path('im.jpg')):
        """Save crops under their predicted class names."""
        if self.boxes is not None:
            for detection in self.boxes:
                save_one_box(detection.xyxy, self.orig_img.copy(),
                             file=Path(save_dir) / self.names[int(detection.cls)] / f'{Path(file_name)}.jpg',
                             BGR=True)

    def tojson(self, normalize=False):
        """Serialize detection boxes and scores as JSON."""
        import json

        results = []
        h, w = self.orig_shape if normalize else (1, 1)
        for x1, y1, x2, y2, score, class_id in self.boxes.cpu().data.tolist() if self.boxes is not None else []:
            class_id = int(class_id)
            box = {'x1': x1 / w, 'y1': y1 / h, 'x2': x2 / w, 'y2': y2 / h}
            results.append({'name': self.names[class_id], 'class': class_id, 'confidence': score, 'box': box})
        return json.dumps(results, indent=2)


class Boxes(BaseTensor):
    """
    A class for storing and manipulating detection boxes.

    Args:
        boxes (torch.Tensor | numpy.ndarray): A tensor or numpy array containing the detection boxes,
            with shape (num_boxes, 6). The last two columns contain confidence and class values.
        orig_shape (tuple): Original image size, in the format (height, width).

    Attributes:
        xyxy (torch.Tensor | numpy.ndarray): The boxes in xyxy format.
        conf (torch.Tensor | numpy.ndarray): The confidence values of the boxes.
        cls (torch.Tensor | numpy.ndarray): The class values of the boxes.
        xywh (torch.Tensor | numpy.ndarray): The boxes in xywh format.
        xyxyn (torch.Tensor | numpy.ndarray): The boxes in xyxy format normalized by original image size.
        xywhn (torch.Tensor | numpy.ndarray): The boxes in xywh format normalized by original image size.
        data (torch.Tensor): The raw bboxes tensor (alias for `boxes`).

    Methods:
        cpu(): Move the object to CPU memory.
        numpy(): Convert the object to a numpy array.
        cuda(): Move the object to CUDA memory.
        to(*args, **kwargs): Move the object to the specified device.
    """

    def __init__(self, boxes, orig_shape) -> None:
        """Initialize the Boxes class."""
        if boxes.ndim == 1:
            boxes = boxes[None, :]
        if boxes.shape[-1] != 6:
            raise ValueError(f'Expected 6 values per ACT-Net detection, got {boxes.shape[-1]}')
        super().__init__(boxes, orig_shape)

    @property
    def xyxy(self):
        """Return the boxes in xyxy format."""
        return self.data[:, :4]

    @property
    def conf(self):
        """Return the confidence values of the boxes."""
        return self.data[:, -2]

    @property
    def cls(self):
        """Return the class values of the boxes."""
        return self.data[:, -1]

    @property
    @lru_cache(maxsize=2)  # maxsize 1 should suffice
    def xywh(self):
        """Return the boxes in xywh format."""
        return ops.xyxy2xywh(self.xyxy)

    @property
    @lru_cache(maxsize=2)
    def xyxyn(self):
        """Return the boxes in xyxy format normalized by original image size."""
        xyxy = self.xyxy.clone() if isinstance(self.xyxy, torch.Tensor) else np.copy(self.xyxy)
        xyxy[..., [0, 2]] /= self.orig_shape[1]
        xyxy[..., [1, 3]] /= self.orig_shape[0]
        return xyxy

    @property
    @lru_cache(maxsize=2)
    def xywhn(self):
        """Return the boxes in xywh format normalized by original image size."""
        xywh = ops.xyxy2xywh(self.xyxy)
        xywh[..., [0, 2]] /= self.orig_shape[1]
        xywh[..., [1, 3]] /= self.orig_shape[0]
        return xywh
