# Ultralytics YOLO, AGPL-3.0 license

"""Pair registered RGB and thermal images by relative filename stem."""

from pathlib import Path

import cv2
import numpy as np

from .utils import IMG_FORMATS


def _image_index(directory):
    images = {}
    for path in sorted(directory.rglob('*')):
        if path.suffix[1:].lower() not in IMG_FORMATS or not path.is_file():
            continue
        stem = path.relative_to(directory).with_suffix('').as_posix().casefold()
        if stem in images:
            raise ValueError(f'Duplicate image stem {stem!r} in {directory}: {images[stem].name}, {path.name}')
        images[stem] = path
    if not images:
        raise FileNotFoundError(f'No images found in {directory}')
    return images


def pair_rgb_tir(rgb_source, tir_source):
    """Return one file pair or all matched pairs below two local image directories."""
    rgb_source, tir_source = Path(rgb_source).resolve(), Path(tir_source).resolve()
    for source in (rgb_source, tir_source):
        if not source.exists():
            raise FileNotFoundError(f'RGB-T source does not exist: {source}')
    if rgb_source.is_file() and tir_source.is_file():
        if any(source.suffix[1:].lower() not in IMG_FORMATS for source in (rgb_source, tir_source)):
            raise ValueError('Paired RGB-T file sources must both be images.')
        return [(rgb_source, tir_source)]
    if not (rgb_source.is_dir() and tir_source.is_dir()):
        raise ValueError('Provide either two image files or two image directories for RGB-T input.')

    rgb_images, tir_images = _image_index(rgb_source), _image_index(tir_source)
    missing_tir = sorted(rgb_images.keys() - tir_images.keys())
    missing_rgb = sorted(tir_images.keys() - rgb_images.keys())
    if missing_tir or missing_rgb:
        raise ValueError(
            f'Unmatched files between {rgb_source} and {tir_source}. '
            f'Missing TIR ({len(missing_tir)}): {missing_tir[:5]}. '
            f'Missing RGB ({len(missing_rgb)}): {missing_rgb[:5]}.'
        )
    return [(rgb, tir_images[stem]) for stem, rgb in rgb_images.items()]


def read_rgb_tir(rgb_file, tir_file):
    """Read a registered pair as BGR and 8-bit grayscale images of the same size."""
    rgb_bytes = np.fromfile(rgb_file, dtype=np.uint8)
    tir_bytes = np.fromfile(tir_file, dtype=np.uint8)
    rgb = cv2.imdecode(rgb_bytes, cv2.IMREAD_COLOR) if rgb_bytes.size else None
    tir = cv2.imdecode(tir_bytes, cv2.IMREAD_GRAYSCALE) if tir_bytes.size else None
    if rgb is None or tir is None:
        raise ValueError(f'Unable to decode RGB-T image: {rgb_file if rgb is None else tir_file}')
    if rgb.shape[:2] != tir.shape:
        raise ValueError(
            f'RGB-T images must have matching dimensions. RGB {rgb_file}: {rgb.shape[:2]}, '
            f'TIR {tir_file}: {tir.shape}.'
        )
    return rgb, tir


def tir_path_for_split(data, split, channels):
    """Match the input channel count to the dataset split and return its thermal directory."""
    key = f'{split}_tir'
    path = data.get(key)
    if channels == 4 and not path:
        raise ValueError(f'The four-channel RGB-T model requires {key!r} in the dataset YAML.')
    if path and channels != 4:
        raise ValueError(f'The dataset specifies {key!r}, which requires a four-channel RGB-T model.')
    return path
