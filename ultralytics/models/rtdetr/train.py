# Ultralytics YOLO 🚀, AGPL-3.0 license

import math
import random
from copy import copy

import numpy as np
import torch.nn.functional as F

from ultralytics.data import build_dataloader
from ultralytics.data.rgbt import tir_path_for_split
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import RANK, colorstr
from ultralytics.utils.plotting import plot_images, plot_labels, plot_results
from ultralytics.utils.torch_utils import de_parallel, torch_distributed_zero_first

from .val import RTDETRDataset, RTDETRValidator


class RTDETRTrainer(BaseTrainer):
    """Train ACT-Net on a detection dataset."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Build the model with the dataset's class count and optionally load weights."""
        model = RTDETRDetectionModel(cfg, nc=self.data['nc'], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode='val', batch=None):
        """Build a detection dataset with images stretched to the input size."""
        split = 'test' if mode == 'val' and not self.data.get('val') else mode
        channels = (getattr(de_parallel(self.model), 'yaml', None) or {}).get('ch', 3)
        return RTDETRDataset(img_path=img_path,
                             tir_path=tir_path_for_split(self.data, split, channels),
                             imgsz=self.args.imgsz,
                             batch_size=batch,
                             augment=mode == 'train',
                             hyp=self.args,
                             rect=False,
                             cache=self.args.cache or None,
                             prefix=colorstr(f'{mode}: '),
                             data=self.data)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        """Build a data loader, sharing the dataset cache across distributed workers."""
        assert mode in ('train', 'val')
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        workers = self.args.workers if mode == 'train' else self.args.workers * 2
        return build_dataloader(dataset, batch_size, workers, shuffle=mode == 'train', rank=rank)

    def get_validator(self):
        """Build the validation runner and set the names of the reported losses."""
        self.loss_names = 'giou_loss', 'cls_loss', 'l1_loss'
        return RTDETRValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    def preprocess_batch(self, batch):
        """Scale and optionally resize a batch of images for training."""
        images = batch['img'].to(self.device, non_blocking=True).float() / 255
        if self.args.multi_scale:
            size = random.randrange(self.args.imgsz // 2, self.args.imgsz * 3 // 2 + self.stride)
            size = size // self.stride * self.stride
            scale = size / max(images.shape[2:])
            if scale != 1:
                shape = [math.ceil(dimension * scale / self.stride) * self.stride for dimension in images.shape[2:]]
                images = F.interpolate(images, size=shape, mode='bilinear', align_corners=False)
        batch['img'] = images
        return batch

    def set_model_attributes(self):
        """Attach dataset class names and training arguments to the model."""
        self.model.nc = self.data['nc']
        self.model.names = self.data['names']
        self.model.args = self.args

    def label_loss_items(self, loss_items=None, prefix='train'):
        """Return loss names or associate each name with its loss value."""
        keys = [f'{prefix}/{name}' for name in self.loss_names]
        if loss_items is None:
            return keys
        return dict(zip(keys, [round(float(loss), 5) for loss in loss_items]))

    def progress_string(self):
        """Format the header of the training progress table."""
        columns = ('Epoch', 'GPU_mem', *self.loss_names, 'Instances', 'Size')
        return '\n' + ''.join(f'{column:>11}' for column in columns)

    def plot_training_samples(self, batch, ni):
        """Plot training samples with their annotations."""
        plot_images(images=batch['img'][:, :3],
                    batch_idx=batch['batch_idx'],
                    cls=batch['cls'].squeeze(-1),
                    bboxes=batch['bboxes'],
                    paths=batch['im_file'],
                    fname=self.save_dir / f'train_batch{ni}.jpg',
                    on_plot=self.on_plot)

    def plot_metrics(self):
        """Plot metrics from the training CSV."""
        plot_results(file=self.csv, on_plot=self.on_plot)

    def plot_training_labels(self):
        """Plot class and bounding-box distributions from the training dataset."""
        boxes = np.concatenate([label['bboxes'] for label in self.train_loader.dataset.labels], 0)
        classes = np.concatenate([label['cls'] for label in self.train_loader.dataset.labels], 0)
        plot_labels(boxes, classes.squeeze(), names=self.data['names'], save_dir=self.save_dir, on_plot=self.on_plot)
