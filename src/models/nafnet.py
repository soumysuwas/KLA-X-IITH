"""
NAFNet: Nonlinear Activation Free Network for Image Restoration.
Paper: https://arxiv.org/abs/2204.04676 (ECCV 2022)
Key insight: Replace all nonlinear activations with SimpleGate (channel-wise multiplication).
This reduces memory bandwidth requirements and accelerates throughput significantly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGate(nn.Module):
    """Split channels in half, multiply together. No activation function needed."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class LayerNorm2d(nn.Module):
    """LayerNorm adapted for 2D feature maps (NCHW format)."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class NAFBlock(nn.Module):
    """
    Core NAFNet building block.
    Replaces GELU with SimpleGate and uses Channel Attention instead of CA with Sigmoid.
    """
    def __init__(self, c: int, DW_Expand: int = 2, FFN_Expand: int = 2, drop_out_rate: float = 0.0):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)

        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, padding=0, stride=1, groups=1, bias=True),
        )

        # SimpleGate replaces nonlinear activation
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = inp

        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    """
    NAFNet for image restoration with super-resolution (128→256).
    Encoder-decoder (U-Net style) with NAFBlocks.
    
    Args:
        img_channel: Input image channels (1 for grayscale)
        width: Base feature width
        middle_blk_num: Number of blocks at the bottleneck
        enc_blk_nums: List of block counts per encoder stage
        dec_blk_nums: List of block counts per decoder stage
        upscale: Super-resolution scale factor (2 for 128→256)
    """
    def __init__(
        self,
        img_channel: int = 1,
        width: int = 32,
        middle_blk_num: int = 1,
        enc_blk_nums: list = [1, 1, 1, 28],
        dec_blk_nums: list = [1, 1, 1, 1],
        upscale: int = 2,
    ):
        super().__init__()
        self.upscale = upscale

        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, stride=1, groups=1, bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))  # stride-2 downsample
            chan *= 2

        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))

        # Super-resolution head: upsample 2× using PixelShuffle
        if upscale > 1:
            self.sr_head = nn.Sequential(
                nn.Conv2d(width, width * (upscale ** 2), 3, padding=1),
                nn.PixelShuffle(upscale),
                nn.Conv2d(width, img_channel, 3, padding=1),
            )
        else:
            self.sr_head = nn.Conv2d(width, img_channel, 3, padding=1)

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)

        x = self.intro(inp)

        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, reversed(encs)):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)

        # The SR head upsamples from input resolution (128) → output (256)
        out = self.sr_head(x)
        return out[:, :, :H * self.upscale, :W * self.upscale]

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x


def build_nafnet_small(upscale: int = 2) -> NAFNet:
    """Fast baseline model — trains in ~45min on A100."""
    return NAFNet(
        img_channel=1,
        width=32,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 28],
        dec_blk_nums=[1, 1, 1, 1],
        upscale=upscale,
    )


def build_nafnet_base(upscale: int = 2) -> NAFNet:
    """Baseline NAFNet — higher capacity, ~2× slower."""
    return NAFNet(
        img_channel=1,
        width=64,
        middle_blk_num=12,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2],
        upscale=upscale,
    )


if __name__ == "__main__":
    # Quick sanity check
    model = build_nafnet_small()
    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")  # Should be [2, 1, 256, 256]
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters:   {params:,}")
