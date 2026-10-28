"""A basic Vision Transformer classifier, with no pretrained weights."""

import torch
from torch import nn


# INPUT: a batch of normalized RGB images, normally [B, 3, 128, 128].
# PROCESS: patches -> token sequence -> attention -> whole-image summary.
# OUTPUT: [B, 2] raw scores in label order [not_cat, cat]. B is the batch size.
#
# Reading guide: __init__ creates reusable layers and learned vectors once;
# forward applies them whenever training/train.py calls model(images). Training,
# loss, and weight updates live there; importing this file starts no training.
class CatViT(nn.Module):
    """Split an image into patches and classify its learned class token.

    The default 128 x 128 image becomes 64 patches of size 16 x 16. A class
    token makes the sequence length 65. Forward returns raw class logits.
    """

    # 1. CHOOSE VALID DIMENSIONS before building the model.
    def __init__(
        self,
        num_classes: int = 2,
        image_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        for name, value in (
            ("num_classes", num_classes),
            ("image_size", image_size),
            ("patch_size", patch_size),
            ("embed_dim", embed_dim),
            ("depth", depth),
            ("num_heads", num_heads),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        # Patches must tile the image exactly. Attention divides the embedding
        # width evenly among heads (defaults: 128 / 4 = 32 numbers per head).
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if mlp_ratio <= 0 or int(embed_dim * mlp_ratio) < 1:
            raise ValueError("mlp_ratio must produce a positive feedforward width")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.num_patches = (image_size // patch_size) ** 2

        # 2. BUILD THE TOKEN REPRESENTATION: patches, summary, and positions.
        # Treat the image as a sequence of patches. With the defaults, 128x128
        # becomes an 8x8 grid of 16x16 RGB patches: 64 patches in total.
        # This convolution is a convenient implementation of the SAME learned
        # linear projection applied separately to every non-overlapping patch.
        # Each patch's 16*16*3 pixel values become a 128-number embedding.
        self.patch_embedding = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        # The class token is a learned starting vector, not a known label. After
        # attention, its updated vector becomes the whole-image summary.
        # nn.Parameter tells PyTorch to learn this vector just like layer weights.
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Attention by itself does not know patch locations. Learned position
        # vectors identify where each patch sits (plus the class-token slot).
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim)
        )
        self.embedding_dropout = nn.Dropout(dropout)

        # 3. BUILD THE TRANSFORMER STACK that relates patches to one another.
        # Each block first uses self-attention to mix information between tokens,
        # then a small feedforward network to process each token. Four attention
        # heads learn different relationships; they do not correspond to fixed
        # image regions. Residual connections preserve a path for information
        # and gradients through the stack. PyTorch implements these details.
        # Construct each layer separately so their random initial weights differ.
        self.encoder = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    # Each token's feedforward network expands 128 -> 512 by
                    # default, applies GELU, then projects back to width 128.
                    dim_feedforward=int(embed_dim * mlp_ratio),
                    dropout=dropout,
                    activation="gelu",
                    # Token tensors use (batch, sequence length, embedding width).
                    batch_first=True,
                    # Normalize before attention/feedforward inside each block.
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        # 4. BUILD THE CLASSIFIER for the summary token, then initialize vectors.
        # Normalize the final image summary, then map it to [not_cat, cat] scores.
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        # Replace the placeholder zeros with small random starting values.
        # These are learned from scratch; no pretrained weights are loaded.
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    # 5. USE THE MODEL: transform each incoming batch into class scores.
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, 3, image_size, image_size)`` images to class logits."""
        # Fixed-size position embeddings require the configured image size.
        # data/cat_data.py performs that resizing before this method is called.
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("CatViT expects images with shape (batch, 3, height, width)")
        if tuple(images.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(
                f"CatViT expects {self.image_size} x {self.image_size} images; "
                f"received {tuple(images.shape[-2:])}"
            )
        if not images.is_floating_point():
            raise ValueError("CatViT expects floating-point images, not raw uint8 pixels")

        # 5a. Turn the image grid into a sequence of patch embeddings.
        # B = batch size; D = embedding width; P = patch size.
        # Defaults: Bx3x128x128 -> Bx128x8x8 -> Bx128x64 -> Bx64x128.
        # flatten joins the patch-grid axes; transpose puts patches before D.
        patches = self.patch_embedding(images).flatten(2).transpose(1, 2)
        # 5b. Add the summary token and the location of each token in the image.
        # Give each image the same learned starting class token. expand shares
        # the parameter across the batch; it does not create new learned weights.
        # The -1 arguments mean "keep the existing size of this dimension."
        class_tokens = self.class_token.expand(images.shape[0], -1, -1)
        # Put the class token first: the default sequence now has 65 tokens.
        tokens = torch.cat((class_tokens, patches), dim=1)
        # The same position vectors are added to every image. Dropout randomly
        # hides embedding values during training and is disabled by model.eval().
        tokens = self.embedding_dropout(tokens + self.position_embedding)
        # 5c. Mix information between tokens; the shape stays Bx65x128 throughout.
        tokens = self.encoder(tokens)
        # 5d. Select token zero (the image summary), not patch zero. Return Bx2 raw
        # logits; CrossEntropyLoss handles the probability conversion in training.
        return self.head(self.norm(tokens[:, 0]))
