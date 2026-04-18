from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.constants import CLASS_NAMES
from src.data_loading import make_loader, load_numpy_split
from src.models.deeppacket_cnn import DeepPacketCNN


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False


def get_device(device_name: str) -> torch.device:
    requested = device_name.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA device is available.")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but no MPS device is available.")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {device_name}")


def evaluate(model: nn.Module, loader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            preds = logits.argmax(dim=1)
            total_loss += loss.item() * batch_y.size(0)
            total_correct += (preds == batch_y).sum().item()
            total_count += batch_y.size(0)
    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def confusion_matrix(model: nn.Module, loader, device: torch.device, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            preds = model(batch_x).argmax(dim=1).cpu().numpy()
            truth = batch_y.numpy()
            for t, p in zip(truth, preds):
                matrix[t, p] += 1
    return matrix


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed, args.deterministic)
    device = get_device(args.device)
    if device.type == "cuda" and not args.deterministic:
        torch.backends.cudnn.benchmark = True
    x_train, _ = load_numpy_split(args.data_dir, "train", normalize=True)
    input_size = int(x_train.shape[1])

    train_loader = make_loader(args.data_dir, "train", args.batch_size, True, normalize=True)
    valid_loader = make_loader(args.data_dir, "valid", args.batch_size, False, normalize=True)
    test_loader = make_loader(args.data_dir, "test", args.batch_size, False, normalize=True)

    model = DeepPacketCNN(
        input_size=input_size,
        num_classes=len(CLASS_NAMES),
        dropout=args.dropout,
        dense_dims=args.dense_dims,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_valid_acc = -1.0
    best_epoch = -1
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * batch_y.size(0)
            total_correct += (preds == batch_y).sum().item()
            total_count += batch_y.size(0)

        train_loss = total_loss / max(total_count, 1)
        train_acc = total_correct / max(total_count, 1)
        valid_loss, valid_acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step(valid_acc)

        lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "valid_loss": valid_loss,
                "valid_acc": valid_acc,
            }
        )
        print(
            f"epoch={epoch} lr={lr:.6f} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"valid_loss={valid_loss:.4f} valid_acc={valid_acc:.4f}"
        , flush=True)

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint.")

    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    cm = confusion_matrix(model, test_loader, device, len(CLASS_NAMES))
    print(f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
            "input_size": input_size,
            "dropout": args.dropout,
            "dense_dims": args.dense_dims,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_valid_acc": best_valid_acc,
            "data_dir": str(args.data_dir),
        },
        args.output_dir / "deeppacket_cnn.pt",
    )
    metrics = {
        "device": str(device),
        "seed": args.seed,
        "deterministic": args.deterministic,
        "data_dir": str(args.data_dir),
        "best_epoch": best_epoch,
        "best_valid_acc": best_valid_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "history": history,
        "confusion_matrix": cm.tolist(),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    train_config = {
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "dense_dims": args.dense_dims,
        "device": args.device,
        "seed": args.seed,
        "deterministic": args.deterministic,
    }
    (args.output_dir / "train_config.json").write_text(
        json.dumps(train_config, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PyTorch DeepPacket-style CNN.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/lipingfan/研究生/实验/数据集/encrypted_traffic_lab/data/models_deeppacket"),
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--dense-dims", type=int, nargs="+", default=[600, 500, 400, 300, 200, 100, 50])
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic backend settings for reproducible training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
