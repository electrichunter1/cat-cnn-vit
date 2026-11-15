"""Portable definitions matching the historical nine scratch architectures."""

from torch import nn
from torchvision.models import efficientnet_b0
from torchvision.models.resnet import BasicBlock

from models.cat_CNN import CatCNN
from models.cat_ViT import CatViT


ARCHITECTURES = ("cnn32", "cnn64", "cnn128", "resnet18_half", "vit128",
                 "vit256", "convstem_vit128", "efficientnet_b0", "deit_tiny")


class WideCNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        blocks, previous = [], 3
        for channels in (width, width * 2, width * 4):
            blocks.extend((nn.Conv2d(previous, channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.MaxPool2d(2)))
            previous = channels
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(.1), nn.Linear(width * 4, 2))

    def forward(self, images):
        return self.classifier(self.features(images))


class HalfResnet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 7, 2, 3, bias=False)
        self.bn1, self.relu = nn.BatchNorm2d(32), nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        stages, previous = [], 32
        for index, channels in enumerate((32, 64, 128, 256)):
            stride = 1 if index == 0 else 2
            down = None if stride == 1 and previous == channels else nn.Sequential(
                nn.Conv2d(previous, channels, 1, stride, bias=False), nn.BatchNorm2d(channels))
            stages.append(nn.Sequential(BasicBlock(previous, channels, stride, down),
                                        BasicBlock(channels, channels)))
            previous = channels
        self.stages = nn.Sequential(*stages)
        self.pool, self.fc = nn.AdaptiveAvgPool2d(1), nn.Linear(256, 2)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, images):
        x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        return self.fc(self.pool(self.stages(x)).flatten(1))


def make_model(architecture, size=224):
    if architecture not in ARCHITECTURES or size != 224:
        raise ValueError("The equalized grid requires a named architecture at 224 pixels")
    if architecture.startswith("cnn"):
        return CatCNN() if architecture == "cnn32" else WideCNN(int(architecture[3:]))
    if architecture == "resnet18_half":
        return HalfResnet18()
    if architecture == "efficientnet_b0":
        model = efficientnet_b0(weights=None, num_classes=2)
        model.classifier[1] = nn.Linear(1280, 2)
        return model
    if architecture in ("vit128", "vit256", "convstem_vit128"):
        width = 256 if architecture == "vit256" else 128
        model = CatViT(image_size=size, embed_dim=width, num_heads=width // 32)
        if architecture == "convstem_vit128":
            layers, previous = [], 3
            for channels in (16, 32, 64, 128):
                layers.extend((nn.Conv2d(previous, channels, 3, 2, 1, bias=False),
                               nn.BatchNorm2d(channels), nn.ReLU(inplace=True)))
                previous = channels
            model.patch_embedding = nn.Sequential(*layers)
        return model
    import timm
    if timm.__version__ != "1.0.30":
        raise RuntimeError("The frozen DeiT implementation requires timm 1.0.30")
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False,
                              num_classes=2, drop_rate=0., drop_path_rate=.1)
    model.head = nn.Linear(192, 2)
    for block in model.blocks:
        block.attn.fused_attn = False
    if sum(p.numel() for p in model.parameters()) != 5524802:
        raise RuntimeError("DeiT parameter count differs from frozen architecture")
    return model
