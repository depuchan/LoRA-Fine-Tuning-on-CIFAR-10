# LoRA Fine-Tuning on CIFAR-10

Fine-tuning a pretrained ResNet-18 on CIFAR-10 using Low-Rank Adaptation (LoRA),
achieving 94.6% of full fine-tuning accuracy with only 0.28% of the trainable parameters.

---

## What is LoRA?

Instead of updating all weights during fine-tuning, LoRA freezes the original weights
and injects two small trainable matrices A and B into each layer:

```
Output = Frozen_W(x) + (B @ A)(x) * (alpha / r)
```

where r is the rank (e.g. 4), kept much smaller than the layer dimensions.
At inference, A and B can be merged back into W with zero overhead.

---

## Architecture

- **Base model:** ResNet-18 pretrained on ImageNet
- **Dataset:** CIFAR-10 (10 classes, 50k train / 10k test)
- **LoRA targets:** All Conv2d layers (via 1x1 conv adapters) + final Linear layer
- **Rank:** r=4, alpha=8
- **BatchNorm:** Kept frozen throughout (ImageNet stats preserved)
- **Optimizer:** AdamW + CosineAnnealingLR, lr=3e-4
- **Training:** Mixed precision (AMP) on T4 GPU

---

## Results

| Model | Test Accuracy | Trainable Params | vs Full |
|---|---|---|---|
| Full fine-tune | 94.41% | 11,181,642 | - |
| LoRA (r=4) | 89.30% | 31,284 | 357x fewer |

**94.6% accuracy retention with 0.28% of the parameters.**

Hardest classes for LoRA: `cat` (-8.6%) and `bird` (-7.3%) due to high visual similarity
with neighbouring classes. Easiest: `frog` (-2.5%) and `ship` (-2.6%).

---

## Project Structure

```
phase1_lora_layer.py    # LoRALayer (Linear) and LoRAConvLayer (Conv2d)
phase2_inject_lora.py   # Recursive injection into ResNet-18
phase3_train.py         # Training loop with AMP and checkpointing
phase4_validate.py      # Per-class accuracy, efficiency report, CSV export
```

## Usage

```bash
pip install torch torchvision
python phase3_train.py   # trains both models, saves checkpoints
python phase4_validate.py
```
