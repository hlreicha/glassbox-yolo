import math
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import List

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from glassbox_yolo.engine.utils import feats_to_boxes, generate_anchors

from .conv import Conv, DWConv


@contextmanager
def _replay_batchnorm(branch: nn.Module) -> Iterator[None]:
    # Replay needs batch statistics, but must not update persistent running statistics twice.
    buffers = [
        (bn, name, buf)
        for bn in branch.modules()
        if isinstance(bn, nn.BatchNorm2d)
        for name, buf in bn.named_buffers(recurse=False)
    ]
    try:
        for bn, name, buf in buffers:
            setattr(bn, name, buf.clone())
        yield
    finally:
        for bn, name, buf in buffers:
            setattr(bn, name, buf)


def _checkpoint_branch(branch: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return checkpoint(branch, x, use_reentrant=False, context_fn=lambda: (nullcontext(), _replay_batchnorm(branch)))


class DFL(nn.Module):
    def __init__(self, positions_dist: int = 16) -> None:
        super().__init__()
        self.positions_dist = positions_dist
        self.conv = nn.Conv2d(positions_dist, 1, 1, bias=False).requires_grad_(False)
        weight = torch.arange(positions_dist, dtype=torch.float32).view(1, positions_dist, 1, 1)
        self.conv.weight.data.copy_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, a = x.shape
        x = x.view(b, 4, self.positions_dist, a).softmax(2).transpose(2, 1)
        return self.conv(x).view(b, 4, a)


class Detect(nn.Module):
    """Detection head."""

    dynamic = False
    export = False
    shape = None

    def __init__(
        self,
        number_classes: int,
        channels: List[int],
        img_size: int = 640,
        strides: List[int] | None = None,
        is_aux: bool = False,
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("Detect head requires at least one input channel entry")

        resolved_strides = strides if strides is not None else [8, 16, 32]
        self.number_classes = number_classes
        self.len_of_channels = len(channels)
        self.reg_max = 16
        self.no = self.number_classes + self.reg_max * 4
        self.stride = torch.tensor(resolved_strides[: self.len_of_channels])
        self.img_size = img_size
        self.is_aux = is_aux

        bbox_conv_channels = max((16, channels[0] // 4, self.reg_max * 4))
        class_conv_channels = max(channels[0], min(self.number_classes, 100))

        self.bbox_conv = nn.ModuleList(
            nn.Sequential(
                Conv(c, bbox_conv_channels, 3),
                Conv(bbox_conv_channels, bbox_conv_channels, 3),
                nn.Conv2d(bbox_conv_channels, 4 * self.reg_max, 1),
            )
            for c in channels
        )
        self.class_conv = nn.ModuleList(
            self._classification_branch(c, class_conv_channels, number_classes) for c in channels
        )

        self.dfl = DFL(self.reg_max)

    @staticmethod
    def _classification_branch(c: int, hidden: int, nc: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Sequential(DWConv(c, c, 3), Conv(c, hidden, 1)),
            nn.Sequential(DWConv(hidden, hidden, 3), Conv(hidden, hidden, 1)),
            nn.Conv2d(hidden, nc, 1),
        )

    def forward(self, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        recompute = self.is_aux and self.training and torch.is_grad_enabled() and xs[0].is_cuda
        for i in range(self.len_of_channels):
            box, cls = self.bbox_conv[i], self.class_conv[i]
            x = xs[i]
            if recompute:
                xs[i] = torch.cat((_checkpoint_branch(box, x), _checkpoint_branch(cls, x)), 1)
            else:
                xs[i] = torch.cat((box(x), cls(x)), 1)
        if self.training:
            return xs
        outputs = self.process_for_inference(xs)

        return outputs if self.export else (outputs, xs)

    def process_for_inference(self, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        shape = xs[0].shape  # BCHW
        xs_concat = torch.cat([xi.view(shape[0], self.no, -1) for xi in xs], 2)
        if self.dynamic or self.shape != shape:
            self.shape = shape
            self.anchors, self.stride_tensor = generate_anchors(xs, self.stride)
            self.anchors = self.anchors.transpose(0, 1)
            self.stride_tensor = self.stride_tensor.transpose(0, 1)
        box, cls = xs_concat.split((self.reg_max * 4, self.number_classes), 1)
        dbox = feats_to_boxes(self.dfl(box), self.anchors.unsqueeze(0), dim=1) * self.stride_tensor

        return torch.cat((dbox, cls.sigmoid()), 1)

    def bias_init(self) -> None:
        for bbox_conv, class_conv, stride in zip(self.bbox_conv, self.class_conv, self.stride):
            bbox_conv[-1].bias.data[:] = 1.0
            class_conv[-1].bias.data[:] = math.log(5 / self.number_classes / (self.img_size / stride) ** 2)


class DetectV8(Detect):
    @staticmethod
    def _classification_branch(c: int, hidden: int, nc: int) -> nn.Sequential:
        return nn.Sequential(Conv(c, hidden, 3), Conv(hidden, hidden, 3), nn.Conv2d(hidden, nc, 1))
