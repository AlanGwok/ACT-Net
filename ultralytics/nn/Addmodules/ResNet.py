import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

__all__ = ("Blocks", "ConvNormLayer")


def _load_vfe_block():
    """Load VFE-Block.py under a module name that PyTorch can serialize."""
    name = f"{__package__}.VFEBlock"
    path = Path(__file__).with_name("VFE-Block.py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module.VFEBlock


VFEBlock = _load_vfe_block()


class ConvNormLayer(nn.Module):
    def __init__(self,
                 ch_in,
                 ch_out,
                 filter_size,
                 stride,
                 groups=1,
                 act=None):
        super(ConvNormLayer, self).__init__()
        self.act = act
        self.conv = nn.Conv2d(
            in_channels=ch_in,
            out_channels=ch_out,
            kernel_size=filter_size,
            stride=stride,
            padding=(filter_size - 1) // 2,
            groups=groups)

        self.norm = nn.BatchNorm2d(ch_out)

    def forward(self, inputs):
        out = self.conv(inputs)
        out = self.norm(out)
        if self.act:
            out = getattr(F, self.act)(out)
        return out


class Blocks(nn.Module):
    def __init__(self,
                 ch_in,
                 ch_out,
                 count,
                 block,
                 stage_num,
                 att=False,
                 variant='b'):
        super(Blocks, self).__init__()
        self.blocks = nn.ModuleList()
        if block not in ("VFE-Block", "VFEBlock"):
            raise ValueError(f"Blocks requires VFE-Block, got {block!r}.")
        for i in range(count):
            self.blocks.append(
                VFEBlock(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    att=att)
            )
            if i == 0:
                ch_in = ch_out * VFEBlock.expansion

    def forward(self, inputs):
        block_out = inputs
        for block in self.blocks:
            block_out = block(block_out)
        return block_out
