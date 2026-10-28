"""A small convolutional classifier trained from scratch on RGB cat images."""

import torch
from torch import nn


# INPUT: a batch of normalized RGB images, normally [B, 3, 128, 128].
# PROCESS: local filters -> smaller feature maps -> one summary per image.
# OUTPUT: [B, 2] raw scores in label order [not_cat, cat]. B is the batch size.
#
# Reading guide: __init__ builds the layers once; forward sends a batch through
# those same layers whenever training/train.py calls model(images). The training loop
# outside this file compares the scores with labels and updates the weights.
class CatCNN(nn.Module):
    """Three convolutional blocks followed by a two-class classifier.

    ``input_size`` is optional and retained for the original starter API. The
    adaptive pooling layer lets the same model accept different image sizes.
    Forward returns raw logits; use ``CrossEntropyLoss`` directly on them.
    """

    # 1. BUILD THE MODEL: settings, feature extractor, then classifier.
    def __init__(
        self,
        input_size: int | tuple[int, int] | None = None,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        # nn.Module registers the layers below so PyTorch can find their weights
        # for gradient calculation, device transfer, and checkpoint saving.
        super().__init__()
        # 1a. Reject invalid settings early. Three 2x2 pooling operations require
        # at least 8 pixels per side so the feature maps never shrink to zero.
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if input_size is not None:
            size = (input_size, input_size) if isinstance(input_size, int) else input_size
            if (
                not isinstance(size, tuple)
                or len(size) != 2
                or any(not isinstance(value, int) or value < 8 for value in size)
            ):
                raise ValueError("input_size must be an integer >= 8 or an (H, W) tuple >= 8")
        self.input_size = input_size
        self.num_classes = num_classes

        # 1b. Extract visual features with three convolutional blocks.
        # A feature map records how strongly a learned pattern appears at each
        # location. We learn more kinds of patterns (32 -> 64 -> 128 channels)
        # while pooling reduces spatial detail at each stage.
        blocks = []
        in_channels = 3
        for out_channels in (32, 64, 128):
            blocks.extend(
                [
                    # One set of learned 3x3 filters slides over the whole image;
                    # sharing weights lets a pattern be detected in any location.
                    # padding=1 keeps the spatial size; BatchNorm supplies the
                    # learned offset, so the convolution needs no separate bias.
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    # BatchNorm stabilizes feature scales; ReLU adds nonlinearity
                    # so stacking layers can learn more than a linear mapping.
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    # Keep the strongest response in each 2x2 region, halving
                    # height and width. Three blocks turn 128x128 into 16x16.
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        # Sequential runs its layers in order; *blocks unpacks our layer list.
        self.features = nn.Sequential(*blocks)

        # 1c. Turn the feature maps into an image-level decision.
        self.classifier = nn.Sequential(
            # Average each of the 128 feature maps into one number. This gives
            # a fixed-length image summary even when the input size changes.
            nn.AdaptiveAvgPool2d(1),
            # [B, 128, 1, 1] becomes [B, 128]; the batch axis stays separate.
            nn.Flatten(),
            # During training, randomly hide some features to discourage relying
            # on just a few of them. model.eval() switches this behavior off.
            nn.Dropout(dropout),
            # Convert the summary into two scores in the project's label order:
            # [not_cat, cat]. These logits are scores, not probabilities.
            nn.Linear(128, num_classes),
        )

    # 2. USE THE MODEL: this runs for each batch, reusing the layers above.
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Map a floating-point ``(batch, 3, height, width)`` tensor to logits."""
        # data/cat_data.py already resizes and normalizes images. These checks catch
        # a missing batch dimension, incorrect color channels, or raw byte data.
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("CatCNN expects images with shape (batch, 3, height, width)")
        if min(images.shape[-2:]) < 8:
            raise ValueError("CatCNN requires image height and width of at least 8")
        if not images.is_floating_point():
            raise ValueError("CatCNN expects floating-point images, not raw uint8 pixels")
        # Default shape journey (B = images in this batch):
        # Bx3x128x128 -> Bx32x64x64 -> Bx64x32x32 -> Bx128x16x16
        # -> global average -> Bx128 -> classifier -> Bx2.
        # No softmax here: CrossEntropyLoss expects logits and handles it itself.
        return self.classifier(self.features(images))
