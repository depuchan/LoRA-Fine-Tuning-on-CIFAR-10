"""
Phase I: The Core LoRA Layer
=============================
Implements a custom LoRALayer that wraps nn.Linear, freezes original
weights, and introduces two low-rank trainable matrices A and B.

Math:
  Original:  y = xW^T + b
  LoRA:      y = xW^T + b + x(AB)  * (alpha/r)
  where A  R^(in_features  r), B  R^(r  out_features)
"""

import torch
import torch.nn as nn
import math


class LoRALayer(nn.Module):
    """
    Wraps an existing nn.Linear layer with LoRA (Low-Rank Adaptation).

    Args:
        linear     : The nn.Linear layer to wrap.
        r          : Rank of the low-rank decomposition.
        lora_alpha : Scaling factor (controls effective learning rate of LoRA).
        lora_dropout: Dropout probability applied to the LoRA path.
    """

    def __init__(
        self,
        linear: nn.Linear,
        r: int = 4,
        lora_alpha: float = 1.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()

        if r <= 0:
            raise ValueError(f"Rank r must be positive, got {r}")

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r          # W is scaled by alpha/r

        #  Preserve original linear layer 
        self.linear = linear

        # Freeze the original weights entirely
        for param in self.linear.parameters():
            param.requires_grad = False

        in_features  = linear.in_features
        out_features = linear.out_features

        #  Low-rank matrices 
        # A is initialised with kaiming_uniform (standard for weight init)
        # B is initialised to zero  W = BA = 0 at the start of training
        self.lora_A = nn.Parameter(torch.empty(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        #  Optional dropout on LoRA path 
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()

    # 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original frozen path
        base_output = self.linear(x)

        # Low-rank adaptation path: x  dropout  A  B  scale
        lora_output = (self.lora_dropout(x) @ self.lora_A @ self.lora_B) * self.scaling

        return base_output + lora_output

    # 
    def merge_weights(self) -> nn.Linear:
        """
        Permanently fold the LoRA update into the original weight matrix.
        Returns a plain nn.Linear for efficient inference (no LoRA overhead).

        W_merged = W + (A @ B)^T * scaling
        """
        delta_W = (self.lora_A @ self.lora_B).T * self.scaling   # (out, in)

        merged = nn.Linear(
            self.linear.in_features,
            self.linear.out_features,
            bias=self.linear.bias is not None,
        )
        with torch.no_grad():
            merged.weight.copy_(self.linear.weight + delta_W)
            if self.linear.bias is not None:
                merged.bias.copy_(self.linear.bias)

        return merged

    # 
    def extra_repr(self) -> str:
        return (
            f"in={self.linear.in_features}, out={self.linear.out_features}, "
            f"r={self.r}, alpha={self.lora_alpha}, scaling={self.scaling:.4f}"
        )


# 
# LoRAConvLayer  LoRA adapter for nn.Conv2d
# 
class LoRAConvLayer(nn.Module):
    """
    Wraps an existing nn.Conv2d with LoRA via two 11 convolutions.

    Math (per spatial position):
      Original : y = conv(x, W)           W  R^(C_out  C_in  kH  kW)
      LoRA     : y = conv(x, W) + (B  A)(x) * scaling
      where:
        A : nn.Conv2d(C_in,  r,    kernel_size=1, bias=False)   down-project
        B : nn.Conv2d(r,     C_out, kernel_size=1, bias=False)   up-project

    This keeps the spatial kernel (kHkW) frozen and adapts only the
    channel mixing via rank-r 11 convolutions  a clean, parameter-
    efficient factorisation that works for any kernel size.

    Args:
        conv       : The nn.Conv2d layer to wrap.
        r          : Rank of the low-rank decomposition.
        lora_alpha : Scaling factor.
        lora_dropout: Dropout on input before LoRA path.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()

        if r <= 0:
            raise ValueError(f"Rank r must be positive, got {r}")

        self.r          = r
        self.lora_alpha = lora_alpha
        self.scaling    = lora_alpha / r

        #  Freeze original conv 
        self.conv = conv
        for p in self.conv.parameters():
            p.requires_grad = False

        C_in  = conv.in_channels
        C_out = conv.out_channels

        #  LoRA path: two 11 convs 
        # lora_A must match the original conv's stride, padding, dilation
        # so its output spatial size matches base_output exactly.
        # lora_B is always 11 with stride=1 (operates on already-downsampled map).
        self.lora_A = nn.Conv2d(
            C_in, r,
            kernel_size=1,
            stride=conv.stride,       #  must match original to align spatial dims
            padding=0,
            dilation=1,
            bias=False,
        )
        self.lora_B = nn.Conv2d(r, C_out, kernel_size=1, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()

    # 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.conv(x)                                 # frozen path
        lora_output = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_output + lora_output

    # 
    def merge_weights(self) -> nn.Conv2d:
        """
        Fold LoRA update into the original conv weight and return a plain
        nn.Conv2d  zero inference overhead.

        W[c_out, c_in, :, :] = B[c_out, r]  A[r, c_in]  (broadcast over kH,kW)
        Equivalently: W = (B.weight @ A.weight).unsqueeze(-1).unsqueeze(-1) * scaling
        """
        # B.weight: [C_out, r, 1, 1]  A.weight: [r, C_in, 1, 1]
        delta_W = (
            self.lora_B.weight.squeeze(-1).squeeze(-1) @   # [C_out, r]
            self.lora_A.weight.squeeze(-1).squeeze(-1)      # [r,    C_in]
        )  #  [C_out, C_in]

        # Broadcast over kernel spatial dims
        kH, kW  = self.conv.kernel_size
        delta_W = delta_W.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, kH, kW) * self.scaling

        merged = nn.Conv2d(
            self.conv.in_channels, self.conv.out_channels,
            kernel_size=self.conv.kernel_size, stride=self.conv.stride,
            padding=self.conv.padding, dilation=self.conv.dilation,
            groups=self.conv.groups, bias=self.conv.bias is not None,
        )
        with torch.no_grad():
            merged.weight.copy_(self.conv.weight + delta_W)
            if self.conv.bias is not None:
                merged.bias.copy_(self.conv.bias)
        return merged

    # 
    def extra_repr(self) -> str:
        return (
            f"in={self.conv.in_channels}, out={self.conv.out_channels}, "
            f"k={self.conv.kernel_size}, r={self.r}, "
            f"alpha={self.lora_alpha}, scaling={self.scaling:.4f}"
        )


#  Utility: count parameters 
def count_parameters(model: nn.Module):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


#  Quick sanity test 
if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. Create a simple linear layer
    linear = nn.Linear(768, 768)
    print(f"Original layer params : {sum(p.numel() for p in linear.parameters()):,}")

    # 2. Wrap it with LoRA (r=4)
    lora_layer = LoRALayer(linear, r=4, lora_alpha=8, lora_dropout=0.05)
    stats = count_parameters(lora_layer)
    print(f"\nLoRALayer stats:")
    print(f"  Total params    : {stats['total']:,}")
    print(f"  Trainable params: {stats['trainable']:,}  "
          f"({100 * stats['trainable'] / stats['total']:.2f}%)")
    print(f"  Frozen params   : {stats['frozen']:,}")
    print(f"\n{lora_layer}")

    # 3. Forward pass
    x = torch.randn(2, 16, 768)   # batch=2, seq_len=16, dim=768
    with torch.no_grad():
        y = lora_layer(x)
    print(f"\nInput shape : {x.shape}")
    print(f"Output shape: {y.shape}")

    # 4. Merge check: output should match after merging
    merged = lora_layer.merge_weights()
    with torch.no_grad():
        y_merged = merged(x)
    max_diff = (y - y_merged).abs().max().item()
    print(f"\nMax diff after weight merge: {max_diff:.2e}  "
          f"({' PASS' if max_diff < 1e-5 else ' FAIL'})")
