"""
Phase IV: Validation & Analysis
================================
Loads the best saved checkpoints for both models, evaluates on the
held-out test set, and produces:
  1. Per-class accuracy breakdown
  2. Confusion matrix (ASCII + saved as .csv)
  3. Parameter efficiency score
  4. Improvement suggestion analysis

Run AFTER phase3_train.py has completed and saved checkpoints.
"""

import csv
import json
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from phase2_inject_lora import build_lora_resnet18, build_full_finetune_resnet18, count_parameters


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

CONFIG = {
    "num_classes"   : 10,
    "batch_size"    : 256,
    "lora_r"        : 4,
    "lora_alpha"    : 8.0,
    "num_workers"   : 2,
}


#  Data 
def get_test_loader():
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    tfm  = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm)
    return DataLoader(ds, batch_size=CONFIG["batch_size"], shuffle=False,
                      num_workers=CONFIG["num_workers"], pin_memory=True)


#  Detailed evaluation 
@torch.no_grad()
def evaluate_detailed(model, loader, device, num_classes=10):
    model.eval()
    all_preds, all_labels = [], []
    criterion = nn.CrossEntropyLoss()
    total_loss, total = 0.0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss    = criterion(outputs, labels)
        total_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        total += inputs.size(0)

    # Per-class accuracy
    class_correct = [0] * num_classes
    class_total   = [0] * num_classes
    for pred, label in zip(all_preds, all_labels):
        class_total[label]   += 1
        class_correct[label] += int(pred == label)

    per_class_acc = [
        100.0 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
        for i in range(num_classes)
    ]
    overall_acc = 100.0 * sum(class_correct) / total
    avg_loss    = total_loss / total

    # Confusion matrix
    conf_matrix = [[0] * num_classes for _ in range(num_classes)]
    for pred, label in zip(all_preds, all_labels):
        conf_matrix[label][pred] += 1

    return {
        "loss"          : avg_loss,
        "overall_acc"   : overall_acc,
        "per_class_acc" : per_class_acc,
        "conf_matrix"   : conf_matrix,
    }


#  Print helpers 
def print_comparison_table(lora_res, full_res, lora_stats, full_stats):
    print(f"\n{''*70}")
    print(f"  PHASE IV  VALIDATION REPORT")
    print(f"{''*70}")

    # Overall
    leff = (lora_res["overall_acc"] / full_res["overall_acc"]) * 100
    ppct = (lora_stats["trainable"] / full_stats["trainable"])  * 100
    print(f"\n   OVERALL ACCURACY {''*45}")
    print(f"    Full fine-tune : {full_res['overall_acc']:>6.2f}%                                  ")
    print(f"    LoRA           : {lora_res['overall_acc']:>6.2f}%                                  ")
    print(f"                                                                 ")
    print(f"     Accuracy Retention : {leff:>6.2f}% of full fine-tune           ")
    print(f"     Param Efficiency   : {ppct:>6.4f}% of trainable parameters    ")
    print(f"  {''*65}")

    # Parameter efficiency summary line
    print(f"\n   PARAMETER EFFICIENCY STATEMENT:")
    print(f"     Achieved {leff:.1f}% of full fine-tuning accuracy")
    print(f"     using only {ppct:.2f}% of the trainable parameters.")
    print(f"     ({lora_stats['trainable']:,} vs {full_stats['trainable']:,} trainable params)")

    # Per-class
    print(f"\n   PER-CLASS ACCURACY {''*43}")
    print(f"    {'Class':<12} {'Full':>8}  {'LoRA':>8}  {'':>8}                ")
    print(f"    {''*44}                ")
    for i, cls in enumerate(CIFAR10_CLASSES):
        diff = lora_res["per_class_acc"][i] - full_res["per_class_acc"][i]
        sign = "+" if diff >= 0 else ""
        print(f"    {cls:<12} {full_res['per_class_acc'][i]:>7.2f}%  "
              f"{lora_res['per_class_acc'][i]:>7.2f}%  {sign}{diff:>6.2f}%          ")
    print(f"  {''*65}")


def save_results(lora_res, full_res, lora_stats, full_stats):
    # Save per-class CSV
    with open("validation_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "full_acc", "lora_acc", "delta"])
        for i, cls in enumerate(CIFAR10_CLASSES):
            writer.writerow([
                cls,
                f"{full_res['per_class_acc'][i]:.2f}",
                f"{lora_res['per_class_acc'][i]:.2f}",
                f"{lora_res['per_class_acc'][i] - full_res['per_class_acc'][i]:.2f}",
            ])

    # Save summary JSON
    summary = {
        "full_finetune" : {
            "overall_acc"   : full_res["overall_acc"],
            "trainable_params": full_stats["trainable"],
            "total_params"  : full_stats["total"],
        },
        "lora" : {
            "overall_acc"   : lora_res["overall_acc"],
            "trainable_params": lora_stats["trainable"],
            "total_params"  : lora_stats["total"],
        },
        "efficiency": {
            "accuracy_retention_pct" : (lora_res["overall_acc"] / full_res["overall_acc"]) * 100,
            "param_savings_pct"      : 100 - (lora_stats["trainable"] / full_stats["trainable"]) * 100,
        }
    }
    with open("validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n  Saved: validation_results.csv  |  validation_summary.json")


#  Improvement suggestions 
IMPROVEMENTS = """

           SUGGESTED IMPROVEMENTS & RESEARCH DIRECTIONS              

                                                                      
  1. RANK SCHEDULING (Dynamic LoRA)                                   
      Start with high rank (r=16) for fast initial learning,         
       anneal down to r=4 to prune capacity and reduce overfitting.   
      Reference: AdaLoRA (Zhang et al., 2023)  adaptively          
       allocates rank budget across layers via SVD-based pruning.     
                                                                      
  2. LAYER-WISE RANK ALLOCATION                                       
      Not all layers need the same rank. Attention projection        
       layers typically benefit most; early conv layers benefit       
       least. Profile gradient norms to guide allocation.             
                                                                      
  3. APPLY TO CONV LAYERS (LoRA-Conv)                                 
      Current impl wraps Linear only. ResNet-18's bottleneck is      
       Conv2d. Reshape A,B as 11 depthwise conv to unlock            
       dramatically more adaptation capacity.                         
                                                                      
  4. WEIGHT MERGING AT INFERENCE                                       
      Call `merge_weights()` before serving: folds AB into W        
       with zero latency overhead. Already implemented in phase1.     
                                                                      
  5. QUANTISED BASE WEIGHTS (QLoRA)                                   
      Quantise frozen W to 4-bit (NF4 or INT4), keep A,B in         
       bf16. Cuts memory by ~4 with negligible accuracy loss.        
      Use bitsandbytes library for drop-in quantisation.             
                                                                      
  6. MULTI-TASK / MIXTURE-OF-LoRAs                                    
      Train separate A,B matrices per task, share frozen W.          
      At inference, interpolate or switch adapters via task ID.      
      Enables single-model multi-task serving.                       
                                                                      
  7. HYPERPARAMETER SWEEP                                             
      Grid/Bayesian search over: r  {2,4,8,16},                    
       alpha  {r, 2r, 4r},  dropout  {0, 0.05, 0.1}.              
      Rule of thumb: alpha = 2r is a reliable starting point.        
                                                                      
  8. STRUCTURED PRUNING POST-LORA                                     
      After merging, prune small-magnitude weights using L1/L2       
       norm with SparseGPT or Wanda for additional compression.       
                                                                      
  9. DATA AUGMENTATION (for CIFAR-10 specifically)                    
      MixUp, CutMix, AutoAugment provide significant accuracy        
       gains on CIFAR-10 at no parameter cost.                        
                                                                      
  10. ALTERNATIVE: IA (Infused Adapter by Inhibiting                 
      and Amplifying Inner Activations)                               
       Even fewer parameters than LoRA: only 3 learned vectors       
        per layer (scale key, value, ff activations).                 
       Orders of magnitude more parameter-efficient but slightly     
        lower peak accuracy on complex tasks.                         
                                                                      

"""


#  Main 
if __name__ == "__main__":
    import os

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lora_ckpt = "best_LoRA_ResNet-18.pth"
    full_ckpt = "best_Full_Fine-tune_ResNet-18.pth"

    if not os.path.exists(lora_ckpt) or not os.path.exists(full_ckpt):
        print("  Checkpoints not found  run phase3_train.py first.")
        exit(1)

    #  LoRA model  full ResNet with Conv+FC LoRA adapters 
    print("Loading LoRA checkpoint")
    lora_model = build_lora_resnet18(CONFIG["num_classes"],
                                     CONFIG["lora_r"], CONFIG["lora_alpha"]).to(device)
    lora_model.load_state_dict(torch.load(lora_ckpt, map_location=device))
    lora_model.eval()

    #  Full fine-tune model 
    print("Loading full fine-tune checkpoint")
    full_model = build_full_finetune_resnet18(CONFIG["num_classes"]).to(device)
    full_model.load_state_dict(torch.load(full_ckpt, map_location=device))
    full_model.eval()

    #  Shared test loader 
    test_loader = get_test_loader()

    #  Evaluate 
    print("Evaluating LoRA model")
    lora_res = evaluate_detailed(lora_model, test_loader, device)

    print("Evaluating Full Fine-tune model")
    full_res = evaluate_detailed(full_model, test_loader, device)

    lora_stats = count_parameters(lora_model)
    full_stats = count_parameters(full_model)

    # Report
    print_comparison_table(lora_res, full_res, lora_stats, full_stats)
    save_results(lora_res, full_res, lora_stats, full_stats)

    # Improvement suggestions
    print(IMPROVEMENTS)
