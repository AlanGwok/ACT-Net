"""ACT-Net layer implementations."""

from importlib import import_module

from .ACM import ACM
from .EPMF import EPMF
from .PSA import PSA
from .ResNet import Blocks, ConvNormLayer, VFEBlock

__all__ = ("ACM", "Blocks", "ConvNormLayer", "EPMF", "PSA", "VFEBlock")

BACKBONE_MODULES = {
    "MobileNetV3": "MobileNetV3",
    "Ghostnetv2": "GhostNetV2",
    "shufflenetv2": "ShuffleNetV2",
    "revcol_tiny": "RevColV1",
    "revcol_small": "RevColV1",
    "revcol_base": "RevColV1",
    "revcol_large": "RevColV1",
    "revcol_xlarge": "RevColV1",
    "repvit_m0_9": "RepViT",
    "EMO_1M": "emo",
}


def build_backbone(name, args):
    """Construct a feature pyramid backbone from its YAML factory name."""
    module = import_module(f".{BACKBONE_MODULES[name]}", __name__)
    return getattr(module, name)(*args)
