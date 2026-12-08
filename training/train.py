"""
Trains the capsule network of one dataset with dynamic routing.

    python training/train.py --dataset mnist --seed 42 --out retrained/

The test split is evaluated after every epoch, and the weights of the first epoch that
reaches the highest test accuracy are saved as capsule_<dataset>_dynamic_seed<seed>.pt, the file name
that explorer/registry.py loads from models/ (the default output folder). The script does
not start if that file already exists.
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from capsule_core import CapsuleNetwork, capsule_loss, reconstruction_loss   # noqa: E402
from explorer.registry import DATASETS, MODELS, ROUTING_ITERS                # noqa: E402

EPOCHS = 300
LEARNING_RATE = 0.001
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 2
GRAD_CLIP_NORM = 5.0
RECON_WEIGHT = 0.0005

# CIFAR-10 only: augmentation of the training images and a learning-rate schedule
AUGMENTED = ("cifar10",)
CROP_PADDING = 4
SCHEDULED = ("cifar10",)
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 150


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_transform(spec):
    if spec.key not in AUGMENTED:
        return spec.transform()
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(spec.img_size, padding=CROP_PADDING),
        transforms.ToTensor(),
        transforms.Normalize(spec.mean, spec.std),
    ])


def loaders(spec):
    train_ds = spec.dataset(train=True)
    train_ds.transform = train_transform(spec)
    train = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=True)
    test = DataLoader(spec.dataset(train=False), batch_size=EVAL_BATCH_SIZE, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=True)
    return train, test


def build_model(spec, device):
    return CapsuleNetwork(in_channels=spec.in_channels, num_classes=len(spec.classes),
                          routing_iters=ROUTING_ITERS,
                          img_width=spec.img_size, img_height=spec.img_size,
                          num_primary_capsules=spec.n_types).to(device)


def train_epoch(model, loader, optimizer, device):
    """One pass over `loader`; returns the mean loss and the training accuracy."""
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        one_hot = F.one_hot(labels, num_classes=model.num_classes).float()

        optimizer.zero_grad()
        v = model(images)[0]
        loss = capsule_loss(one_hot, v) \
            + RECON_WEIGHT * reconstruction_loss(images, model.reconstruct(v, labels))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        correct += (torch.norm(v, dim=-1).argmax(dim=1) == labels).sum().item()
        loss_sum += loss.item() * images.size(0)
        total += images.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        v = model(images)[0]
        correct += (torch.norm(v, dim=-1).argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return correct / total


def train(dataset, seed, epochs=EPOCHS, out_dir=MODELS, device=None):
    """Trains one run and returns (path of the saved weights, their test accuracy)."""
    spec = DATASETS[dataset]
    path = Path(out_dir) / f"capsule_{spec.key}_dynamic_seed{seed}.pt"
    if path.exists():
        raise FileExistsError(f"{path} exists; move it or choose another --out")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    model = build_model(spec, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = None
    if spec.key in SCHEDULED:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE)
    train_loader, test_loader = loaders(spec)

    best_acc, best_state = 0.0, None
    for epoch in range(1, epochs + 1):
        loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        test_acc = evaluate(model, test_loader, device)
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if scheduler:
            scheduler.step(best_acc)
        print(f"{spec.key} seed{seed} epoch {epoch}/{epochs}: loss {loss:.4f}  "
              f"train {train_acc:.4f}  test {test_acc:.4f}  best {best_acc:.4f}", flush=True)

    if best_state is None:
        raise RuntimeError("no epoch reached a test accuracy above zero; nothing saved")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, path)
    print(f"saved {path}")
    return path, best_acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", type=Path, default=MODELS, help="folder for the saved weights")
    args = ap.parse_args()
    train(args.dataset, args.seed, args.epochs, args.out)


if __name__ == "__main__":
    main()
