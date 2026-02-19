"""
Phase II: The Setup  Injecting LoRA into ResNet-18
=====================================================
Recursively replaces target nn.Linear layers in a pretrained
ResNet-18 (torchvision) with LoRALayer wrappers.

ResNet-18 uses nn.Conv2d for most computation, but its final
classifier is an nn.Linear (512  1000). We also demonstrate how
to apply LoRA to the fully-connected layers that appear in more
general vision / text architectures.

Strategy
--------
1. Load pretrained ResNet-18.
2. Replace the final Linear + any Linear inside the layer blocks
   (configurable via `target_modules`).
3. Print a parameter efficiency report.
"""

import torch
import torch.nn as nn
from torchvision import models
from phase1_lora_layer import LoRALayer, LoRAConvLayer, count_parameters


#  Recursive replacement 
def inject_lora(
    model: nn.Module,
    r: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.05,
    exclude_names: list = None,
) -> nn.Module:
    """
    Recursively walk the module tree and replace:
      - nn.Conv2d   LoRAConvLayer  (two 11 conv adapters)
      - nn.Linear   LoRALayer      (two low-rank matrices)

    Skips BatchNorm, downsample shortcuts, and any name in exclude_names.

    Args:
        model        : The pretrained model to modify (in-place).
        r            : LoRA rank.
        lora_alpha   : LoRA scaling factor.
        lora_dropout : Dropout on LoRA path.
        exclude_names: Module name substrings to skip.

    Returns:
        The modified model.
    """
    exclude_names = exclude_names or []

    for name, module in list(model.named_children()):
        if any(ex in name for ex in exclude_names):
            continue

        if isinstance(module, nn.Conv2d):
            # Skip 11 downsample convs inside residual shortcuts 
            # they're structural and adapting them hurts stability.
            if module.kernel_size == (1, 1) and module.stride != (1, 1):
                continue
            print(f"   Conv2d  '{name}'  "
                  f"[{module.in_channels}{module.out_channels}, "
                  f"k={module.kernel_size}]   LoRAConvLayer(r={r})")
            setattr(model, name, LoRAConvLayer(module, r=r, lora_alpha=lora_alpha,
                                               lora_dropout=lora_dropout))

        elif isinstance(module, nn.Linear):
            print(f"   Linear  '{name}'  "
                  f"[{module.in_features}{module.out_features}]   LoRALayer(r={r})")
            setattr(model, name, LoRALayer(module, r=r, lora_alpha=lora_alpha,
                                           lora_dropout=lora_dropout))

        else:
            # Recurse into containers (Sequential, BasicBlock, etc.)
            inject_lora(module, r, lora_alpha, lora_dropout, exclude_names)

    return model


#  Parameter report 
def print_parameter_report(model: nn.Module, model_name: str = "Model"):
    stats = count_parameters(model)
    pct   = 100.0 * stats["trainable"] / stats["total"]
    print(f"\n{''*55}")
    print(f"  {model_name}  Parameter Report")
    print(f"{''*55}")
    print(f"  Total params     : {stats['total']:>12,}")
    print(f"  Trainable params : {stats['trainable']:>12,}  ({pct:.4f}%)")
    print(f"  Frozen params    : {stats['frozen']:>12,}")
    print(f"{''*55}\n")


#  LoRA-adapted ResNet-18 for CIFAR-10 (10 classes) 
def build_lora_resnet18(num_classes: int = 10, r: int = 4, lora_alpha: float = 8.0):
    """
    Returns a ResNet-18 with:
      - Pretrained ImageNet weights.
      - Final FC replaced to output num_classes.
      - All Conv2d layers wrapped with LoRAConvLayer.
      - FC layer wrapped with LoRALayer.
      - BatchNorm layers frozen (running stats kept, affine params frozen).
      - Only LoRA A/B weights are trainable.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Freeze BatchNorm  BN stats are ImageNet-tuned and should stay frozen.
    # Updating BN with small CIFAR-10 batches destabilises training.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for p in module.parameters():
                p.requires_grad = False

    # Freeze downsample (residual shortcut) conv weights  these are
    # structural 11 stride-2 projections. They are skipped by inject_lora
    # but still have requires_grad=True by default, so freeze them explicitly.
    for name, module in model.named_modules():
        if "downsample" in name and isinstance(module, nn.Conv2d):
            for p in module.parameters():
                p.requires_grad = False

    print(f"\nBefore LoRA injection:")
    print_parameter_report(model, "ResNet-18 (pretrained + new head)")

    print("Injecting LoRA layers (Conv2d + Linear)")
    inject_lora(model, r=r, lora_alpha=lora_alpha, lora_dropout=0.05)

    print(f"\nAfter LoRA injection:")
    print_parameter_report(model, "ResNet-18 + LoRA (Conv+FC)")

    return model


#  Baseline: standard fine-tuned ResNet-18 (all weights trainable) 
def build_full_finetune_resnet18(num_classes: int = 10):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    # Unfreeze everything
    for p in model.parameters():
        p.requires_grad = True
    print_parameter_report(model, "ResNet-18 Full Fine-tune")
    return model


#  Main 
if __name__ == "__main__":
    print("=" * 55)
    print("  Phase II: LoRA Injection into ResNet-18")
    print("=" * 55)

    lora_model = build_lora_resnet18(num_classes=10, r=4, lora_alpha=8.0)

    # Verify only LoRA params are trainable
    trainable_names = [n for n, p in lora_model.named_parameters() if p.requires_grad]
    print("Trainable parameter names:")
    for n in trainable_names:
        print(f"  {n}")

    # Quick forward-pass sanity check
    x = torch.randn(4, 3, 224, 224)   # ResNet expects 224224
    out = lora_model(x)
    print(f"\nForward pass: input {x.shape}  output {out.shape}  ")
