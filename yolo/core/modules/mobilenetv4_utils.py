from torch import nn
import timm


_VARIANTS = {
    "hybrid": ("mobilenetv4_hybrid_medium.e500_r224_in1k", (80, 160, 256)),
    "small": ("mobilenetv4_conv_small.e2400_r224_in1k", (64, 96, 128)),
    "conv_medium": ("mobilenetv4_conv_medium.e500_r224_in1k", (80, 160, 256)),
}


def make_mobilenetv4_stages(in_channels, version="hybrid"):
    backbone = load_mobilenetv4_backbone(in_channels, version)
    return tuple(stage(backbone, version)[0] for stage in (MobileNetv4Stage1, MobileNetv4Stage2, MobileNetv4Stage3))


def load_mobilenetv4_backbone(in_channels, version="hybrid"):
    if version not in _VARIANTS:
        raise ValueError(f"Unknown MobileNetV4 variant {version!r}; expected one of {tuple(_VARIANTS)}")
    name, _ = _VARIANTS[version]
    return timm.create_model(name, pretrained=True, in_chans=in_channels)


def MobileNetv4Stage1(backbone, version="hybrid"):
    _, channels = _VARIANTS[version]
    return nn.Sequential(backbone.conv_stem, backbone.bn1, *backbone.blocks[:2]), channels[0]


def MobileNetv4Stage2(backbone, version="hybrid"):
    _, channels = _VARIANTS[version]
    return backbone.blocks[2], channels[1]


def MobileNetv4Stage3(backbone, version="hybrid"):
    _, channels = _VARIANTS[version]
    return backbone.blocks[3], channels[2]
