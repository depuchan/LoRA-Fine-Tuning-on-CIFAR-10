
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from phase2_inject_lora import build_lora_resnet18, build_full_finetune_resnet18, count_parameters

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

CONFIG = {
    "num_classes"  : 10,
    "batch_size"   : 256,
    "num_epochs"   : 15,
    "lr"           : 3e-4,
    "weight_decay" : 1e-4,
    "lora_r"       : 4,
    "lora_alpha"   : 8.0,
    "val_split"    : 0.1,
    "num_workers"  : 4,
    "seed"         : 42,
}


def get_cifar10_loaders(batch_size, val_split, num_workers, seed):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tfm = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    full_train = datasets.CIFAR10(root="./data", train=True,  download=True, transform=train_tfm)
    test_ds    = datasets.CIFAR10(root="./data", train=False, download=True, transform=val_tfm)
    n_val   = int(len(full_train) * val_split)
    n_train = len(full_train) - n_val
    train_ds, val_ds = random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed)
    )
    val_ds.dataset.transform = val_tfm
    kw = dict(num_workers=num_workers, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct  += preds.eq(labels).sum().item()
        total    += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast():
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
        total_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct  += preds.eq(labels).sum().item()
        total    += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


def train_model(model, train_loader, val_loader, config, device, tag="Model"):
    stats     = count_parameters(model)
    pct       = 100.0 * stats["trainable"] / stats["total"]
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["num_epochs"])
    scaler    = GradScaler()

    print("=" * 65)
    print("  Training: " + tag)
    print("  Trainable / Total: {:,} / {:,}  ({:.4f}%)".format(
          stats["trainable"], stats["total"], pct))
    print("=" * 65)
    print("  {:>5}  {:>8}  {:>7}  {:>8}  {:>7}  {:>6}".format(
          "Epoch", "T-Loss", "T-Acc", "V-Loss", "V-Acc", "Time"))
    print("  " + "-" * 55)

    history      = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, config["num_epochs"] + 1):
        t0 = time.time()
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion,
                                        optimizer, scaler, device)
        v_loss, v_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), "best_{}.pth".format(tag.replace(" ", "_")))

        print("  {:>5}  {:>8.4f}  {:>6.2f}%  {:>8.4f}  {:>6.2f}%  {:>5.1f}s".format(
              epoch, t_loss, t_acc, v_loss, v_acc, elapsed))

    print("\n  Best validation accuracy: {:.2f}%".format(best_val_acc))
    return history, best_val_acc


if __name__ == "__main__":
    torch.manual_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: {}  AMP: {}".format(device, device.type == "cuda"))

    train_loader, val_loader, test_loader = get_cifar10_loaders(
        CONFIG["batch_size"], CONFIG["val_split"],
        CONFIG["num_workers"], CONFIG["seed"]
    )

    lora_model = build_lora_resnet18(
        CONFIG["num_classes"], CONFIG["lora_r"], CONFIG["lora_alpha"]
    ).to(device)
    lora_hist, lora_best = train_model(
        lora_model, train_loader, val_loader, CONFIG, device, tag="LoRA ResNet-18"
    )

    full_model = build_full_finetune_resnet18(CONFIG["num_classes"]).to(device)
    full_hist, full_best = train_model(
        full_model, train_loader, val_loader, CONFIG, device, tag="Full Fine-tune ResNet-18"
    )

    criterion = nn.CrossEntropyLoss()
    lora_model.load_state_dict(torch.load("best_LoRA_ResNet-18.pth", map_location=device))
    full_model.load_state_dict(torch.load("best_Full_Fine-tune_ResNet-18.pth", map_location=device))

    _, lora_test_acc = evaluate(lora_model, test_loader, criterion, device)
    _, full_test_acc = evaluate(full_model, test_loader, criterion, device)

    lora_stats = count_parameters(lora_model)
    full_stats  = count_parameters(full_model)
    efficiency  = (lora_test_acc / full_test_acc) * 100
    param_pct   = (lora_stats["trainable"] / full_stats["trainable"]) * 100

    print("=" * 65)
    print("  FINAL TEST RESULTS")
    print("=" * 65)
    print("  LoRA  - Test Acc: {:.2f}%  | Trainable: {:,}".format(
          lora_test_acc, lora_stats["trainable"]))
    print("  Full  - Test Acc: {:.2f}%  | Trainable: {:,}".format(
          full_test_acc, full_stats["trainable"]))
    print("  Accuracy retention : {:.1f}% of full fine-tune".format(efficiency))
    print("  Param ratio        : {:.2f}% of full trainable params".format(param_pct))
    print("=" * 65)
