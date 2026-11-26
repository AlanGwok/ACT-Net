# Ultralytics YOLO 🚀, AGPL-3.0 license

"""Public ACT-Net model API."""

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Optional, Union

from ultralytics.engine.model import Model
from ultralytics.nn.tasks import RTDETRDetectionModel

from .predict import RTDETRPredictor
from .train import RTDETRTrainer
from .val import RTDETRValidator


def _default_model_path(filename='ACT-Net.yaml'):
    """Locate the ACT-Net configuration in a source checkout or an installed wheel."""
    package_parent = Path(__file__).resolve().parents[3]
    for path in (package_parent / filename, package_parent / 'share/act-net' / filename):
        if path.is_file():
            return path
    try:
        package = distribution('ultralytics')
    except PackageNotFoundError:
        package = None
    if package:
        for entry in package.files or ():
            if entry.parts[-3:] == ('share', 'act-net', filename):
                installed_path = Path(package.locate_file(entry))
                if installed_path.is_file():
                    return installed_path
    raise FileNotFoundError(f'{filename} is missing from the source checkout or package installation.')


class RTDETR(Model):
    """Build ACT-Net from its YAML configuration or load a trained checkpoint."""

    def __init__(self, model: Optional[Union[str, Path]] = None) -> None:
        model = model if model is not None else _default_model_path()
        path = Path(model)
        if path.parent == Path('.') and path.name in {'ACT-Net.yaml', 'new_ACT.yaml'} and not path.is_file():
            model = _default_model_path(path.name)
        super().__init__(model=model, task='detect')

    @property
    def task_map(self) -> dict:
        """Map the detection task to the ACT-Net implementations."""
        return {
            'detect': {
                'predictor': RTDETRPredictor,
                'validator': RTDETRValidator,
                'trainer': RTDETRTrainer,
                'model': RTDETRDetectionModel}}
