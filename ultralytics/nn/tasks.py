# Ultralytics YOLO 🚀, AGPL-3.0 license

import ast
import contextlib
from copy import deepcopy

import torch
import torch.nn as nn

from ultralytics.nn.modules import AIFI, Concat, Conv, RTDETRDecoder
from ultralytics.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER, yaml_load
from ultralytics.utils.checks import check_file, check_yaml
from ultralytics.utils.plotting import feature_visualization
from ultralytics.utils.torch_utils import (fuse_conv_and_bn, initialize_weights, intersect_dicts, load_checkpoint,
                                           make_divisible, model_info, time_sync)

from .Addmodules import ACM, BACKBONE_MODULES, Blocks, ConvNormLayer, EPMF, PSA, build_backbone
from .Addmodules.RTDETRNeck import RepC3, RepConv

try:
    import thop
except ImportError:
    thop = None


class BaseModel(nn.Module):
    """Common PyTorch operations for ACT-Net."""

    def forward(self, x, *args, **kwargs):
        """Compute loss for a training batch or predictions for an image tensor."""
        if isinstance(x, dict):
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def _profile_one_layer(self, m, x, dt):
        """
        Profile the computation time and FLOPs of a single layer of the model on a given input. Appends the results to
        the provided list.

        Args:
            m (nn.Module): The layer to be profiled.
            x (torch.Tensor): The input data to the layer.
            dt (list): A list to store the computation time of the layer.

        Returns:
            None
        """
        c = m == self.model[-1] and isinstance(x, list)  # is final layer list, copy input as inplace fix
        flops = thop.profile(m, inputs=[x.copy() if c else x], verbose=False)[0] / 1E9 * 2 if thop else 0  # FLOPs
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        params = sum(parameter.numel() for parameter in m.parameters())
        LOGGER.info(f'{dt[-1]:10.2f} {flops:10.2f} {params:10.0f}  {m.type}')
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True):
        """Fuse convolution branches and batch normalization for inference."""
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse
                elif isinstance(m, Conv) and hasattr(m, 'bn'):
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)
                    del m.bn
                    m.forward = m.forward_fuse
            self.info(verbose=verbose)
        return self

    def is_fused(self):
        """Check whether the supported convolution layers have been fused."""
        return not any(
            (isinstance(m, Conv) and hasattr(m, 'bn')) or (isinstance(m, RepConv) and hasattr(m, 'conv1'))
            for m in self.model.modules()
        )

    def info(self, detailed=False, verbose=True, imgsz=640):
        """
        Prints model information.

        Args:
            detailed (bool): if True, prints out detailed information about the model. Defaults to False
            verbose (bool): if True, prints out the model information. Defaults to False
            imgsz (int): the size of the image that the model will be trained on. Defaults to 640
        """
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def load(self, weights, verbose=True):
        """
        Load the weights into the model.

        Args:
            weights (dict | torch.nn.Module): The pre-trained weights to be loaded.
            verbose (bool, optional): Whether to log the transfer progress. Defaults to True.
        """
        model = weights['model'] if isinstance(weights, dict) else weights  # torchvision models are not dicts
        csd = model.float().state_dict()  # checkpoint state_dict as FP32
        csd = intersect_dicts(csd, self.state_dict())  # intersect
        self.load_state_dict(csd, strict=False)  # load
        if verbose:
            LOGGER.info(f'Transferred {len(csd)}/{len(self.model.state_dict())} items from pretrained weights')


class RTDETRDetectionModel(BaseModel):
    """ACT-Net detection model with an RT-DETR decoder."""

    def __init__(self, cfg='ACT-Net.yaml', ch=3, nc=None, verbose=True):
        super().__init__()
        self.yaml = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        ch = self.yaml['ch'] = self.yaml.get('ch', ch)
        if nc is not None and nc != self.yaml['nc']:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml['nc'] = nc
        self.nc = self.yaml['nc']
        self.model, self.save = parse_model(self.yaml, ch=ch, verbose=verbose)
        self.names = {i: str(i) for i in range(self.nc)}
        self.inplace = self.yaml.get('inplace', True)
        self.stride = torch.tensor([32])

        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info('')

    def init_criterion(self):
        """Initialize the loss criterion for the RTDETRDetectionModel."""
        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        return RTDETRDetectionLoss(nc=self.nc, use_vfl=True)

    def loss(self, batch, preds=None):
        """
        Compute the loss for the given batch of data.

        Args:
            batch (dict): Dictionary containing image and label data.
            preds (torch.Tensor, optional): Precomputed model predictions. Defaults to None.

        Returns:
            (tuple): A tuple containing the total loss and main three losses in a tensor.
        """
        if not hasattr(self, 'criterion'):
            self.criterion = self.init_criterion()

        img = batch['img']
        # NOTE: preprocess gt_bbox and gt_labels to list.
        bs = len(img)
        batch_idx = batch['batch_idx']
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            'cls': batch['cls'].to(img.device, dtype=torch.long).view(-1),
            'bboxes': batch['bboxes'].to(device=img.device),
            'batch_idx': batch_idx.to(img.device, dtype=torch.long).view(-1),
            'gt_groups': gt_groups}

        preds = self.predict(img, batch=targets) if preds is None else preds
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds if self.training else preds[1]
        if dn_meta is None:
            dn_bboxes, dn_scores = None, None
        else:
            dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta['dn_num_split'], dim=2)
            dn_scores, dec_scores = torch.split(dec_scores, dn_meta['dn_num_split'], dim=2)

        dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # (7, bs, 300, 4)
        dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

        loss = self.criterion((dec_bboxes, dec_scores),
                              targets,
                              dn_bboxes=dn_bboxes,
                              dn_scores=dn_scores,
                              dn_meta=dn_meta)
        # NOTE: There are like 12 losses in RTDETR, backward with all losses but only show the main three losses.
        return sum(loss.values()), torch.as_tensor([loss[k].detach() for k in ['loss_giou', 'loss_class', 'loss_bbox']],
                                                   device=img.device)

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False, embed=None):
        """
        Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool, optional): If True, profile the computation time for each layer. Defaults to False.
            visualize (bool, optional): If True, save feature maps for visualization. Defaults to False.
            batch (dict, optional): Ground truth data for evaluation. Defaults to None.
            augment (bool, optional): If True, perform data augmentation during inference. Defaults to False.
            embed (list, optional): A list of feature vectors/embeddings to return.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        y, dt, embeddings = [], [], []  # outputs
        for m in self.model[:-1]:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)
            if getattr(m, 'backbone', False):
                features = _backbone_slots(x)
                y.extend(feature if i in self.save else None for i, feature in enumerate(features))
                x = features[-1]
            else:
                y.append(x if m.i in self.save else None)
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if embed and m.i in embed:
                embeddings.append(nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max(embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        head = self.model[-1]
        x = head([y[j] for j in head.f], batch)  # head inference
        return x


class Ensemble(nn.ModuleList):
    """Ensemble of models."""

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Concatenate the detections from each ACT-Net checkpoint."""
        predictions = [model(x, augment=augment, profile=profile, visualize=visualize)[0] for model in self]
        return torch.cat(predictions, dim=1), None


def torch_safe_load(weight):
    """Load a trusted ACT-Net checkpoint serialized by the training code."""
    file = check_file(weight, suffix='.pt')
    checkpoint = load_checkpoint(file)
    model = None
    if isinstance(checkpoint, dict):
        model = checkpoint.get('ema') or checkpoint.get('model')
    if not isinstance(model, RTDETRDetectionModel):
        raise TypeError(f'{file} does not contain an ACT-Net checkpoint')
    return checkpoint, file


def attempt_load_weights(weights, device=None, inplace=True, fuse=False):
    """Loads an ensemble of models weights=[a,b,c] or a single model weights=[a] or weights=a."""

    ensemble = Ensemble()
    for w in weights if isinstance(weights, list) else [weights]:
        ckpt, w = torch_safe_load(w)  # load ckpt
        args = {**DEFAULT_CFG_DICT, **ckpt['train_args']} if 'train_args' in ckpt else DEFAULT_CFG_DICT.copy()  # combined args
        model = (ckpt.get('ema') or ckpt['model']).to(device).float()  # FP32 model

        # Model compatibility updates
        model.args = args  # attach args to model
        model.pt_path = w  # attach *.pt file path to model
        model.task = 'detect'
        if not hasattr(model, 'stride'):
            model.stride = torch.tensor([32.])

        # Append
        ensemble.append(model.fuse().eval() if fuse and hasattr(model, 'fuse') else model.eval())  # model in eval mode

    # Module updates
    for m in ensemble.modules():
        t = type(m)
        if t in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU):
            m.inplace = inplace
        elif t is nn.Upsample and not hasattr(m, 'recompute_scale_factor'):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model
    if len(ensemble) == 1:
        return ensemble[-1]

    # Return ensemble
    LOGGER.info(f'Ensemble created with {weights}\n')
    for k in 'names', 'yaml':
        setattr(ensemble, k, getattr(ensemble[0], k))
    ensemble.nc = len(ensemble[0].names)
    ensemble.stride = ensemble[torch.argmax(torch.tensor([m.stride.max() for m in ensemble])).int()].stride
    class_counts = [len(model.names) for model in ensemble]
    if any(count != ensemble.nc for count in class_counts):
        raise ValueError(f'Models differ in class counts {class_counts}')
    return ensemble


def attempt_load_one_weight(weight, device=None, inplace=True, fuse=False):
    """Loads a single model weights."""
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**DEFAULT_CFG_DICT, **(ckpt.get('train_args', {}))}  # combine model and default args, preferring model args
    model = (ckpt.get('ema') or ckpt['model']).to(device).float()  # FP32 model

    # Model compatibility updates
    model.args = {k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS}  # attach args to model
    model.pt_path = weight  # attach *.pt file path to model
    model.task = model.args['task'] = 'detect'
    if not hasattr(model, 'stride'):
        model.stride = torch.tensor([32.])

    model = model.fuse().eval() if fuse and hasattr(model, 'fuse') else model.eval()  # model in eval mode

    # Module updates
    for m in model.modules():
        t = type(m)
        if t in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU):
            m.inplace = inplace
        elif t is nn.Upsample and not hasattr(m, 'recompute_scale_factor'):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model and ckpt
    return model, ckpt


def _backbone_slots(features):
    """Match the feature indices of the original RT-DETR backbone configurations."""
    if len(features) == 4:
        return (None, *features)
    if len(features) != 5:
        raise ValueError(f'Expected four or five backbone features, received {len(features)}')
    return features


def parse_model(config, ch, verbose=True):
    """Build the ACT-Net layers from a model YAML dictionary."""
    nc = config['nc']
    depth = config.get('depth_multiple', 1.0)
    width = config.get('width_multiple', 1.0)
    max_channels = float('inf')
    if scales := config.get('scales'):
        scale = config.get('scale') or next(iter(scales))
        depth, width, max_channels = scales[scale]

    modules = {
        'ConvNormLayer': ConvNormLayer,
        'nn.MaxPool2d': nn.MaxPool2d,
        'Blocks': Blocks,
        'Conv': Conv,
        'AIFI': AIFI,
        'nn.Upsample': nn.Upsample,
        'Concat': Concat,
        'ACM': ACM,
        'EPMF': EPMF,
        'PSA': PSA,
        'RepC3': RepC3,
        'RTDETRDecoder': RTDETRDecoder,
    }
    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")

    channels = [ch]
    layers, save = [], []
    for i, (f, n, name, layer_args) in enumerate(config['backbone'] + config['head']):
        args = list(layer_args)
        for j, arg in enumerate(args):
            if arg == 'nc':
                args[j] = nc
            elif isinstance(arg, str):
                with contextlib.suppress(ValueError, SyntaxError):
                    args[j] = ast.literal_eval(arg)

        repeats = n = max(round(n * depth), 1) if n > 1 else n
        if name in BACKBONE_MODULES:
            if i != 0 or f != -1 or n != 1:
                raise ValueError(f'{name} must be the first layer with from=-1 and one repeat')
            layer = build_backbone(name, args)
            layer.backbone = True
            channels = _backbone_slots(layer.width_list)
            layer.i, layer.f = len(channels) - 1, f
            layer.type = f'{type(layer).__module__}.{type(layer).__name__}'
            layer.np = sum(parameter.numel() for parameter in layer.parameters())
            layers.append(layer)
            if verbose:
                LOGGER.info(f'{layer.i:>3}{str(f):>20}{repeats:>3}{layer.np:10.0f}  '
                            f'{layer.type:<45}{str(args):<30}')
            channels = list(channels)
            continue

        if name not in modules:
            raise ValueError(f"Unsupported ACT-Net module {name!r} at layer {i}")
        module = modules[name]
        layer_index = len(channels) if i else 0
        if module in (ConvNormLayer, Blocks, Conv, ACM, RepC3):
            c1, c2 = channels[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if module in (Blocks, ACM, RepC3):
                args.insert(2, n)
                n = 1
        elif module is Concat:
            c2 = sum(channels[j] for j in f)
        elif module is RTDETRDecoder:
            args.insert(1, [channels[j] for j in f])
            c2 = nc + 4
        else:
            c2 = channels[f]
            if module in (AIFI, EPMF, PSA):
                args = [c2, *args]

        layer = nn.Sequential(*(module(*args) for _ in range(n))) if n > 1 else module(*args)
        layer.i, layer.f = layer_index, f
        layer.type = f'{module.__module__}.{module.__name__}'
        layer.np = sum(parameter.numel() for parameter in layer.parameters())
        if verbose:
            LOGGER.info(f'{layer_index:>3}{str(f):>20}{repeats:>3}{layer.np:10.0f}  {layer.type:<45}{str(args):<30}')
        save.extend(j % layer_index for j in ([f] if isinstance(f, int) else f) if j != -1)
        layers.append(layer)
        if i == 0:
            channels = []
        channels.append(c2)
    return nn.Sequential(*layers), sorted(save)


def yaml_model_load(path):
    """Load the ACT-Net model YAML."""
    yaml_file = check_yaml(path)
    config = yaml_load(yaml_file)
    config['yaml_file'] = str(yaml_file)
    return config
