"""Train the robotics sensor classifier."""

import argparse
from pathlib import Path

import torch
from torch import nn, optim

from dataset import CLASS_NAMES, create_dataloaders
from model import SensorClassifier


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = torch.argmax(logits, dim=1)
    return (predictions == labels).float().mean().item()


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy(logits, labels)

    return total_loss / len(dataloader), total_acc / len(dataloader)


def evaluate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss = loss_fn(logits, labels)

            total_loss += loss.item()
            total_acc += accuracy(logits, labels)

    return total_loss / len(dataloader), total_acc / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description="Train robotics sensor classifier")
    parser.add_argument("--csv", default="data/robotics_sensor_data.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--model-path", default="saved_models/sensor_classifier.pth")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes: {CLASS_NAMES}")

    train_loader, test_loader, scaler = create_dataloaders(
        csv_path=args.csv,
        batch_size=args.batch_size,
    )

    model = SensorClassifier(input_features=6, num_classes=4).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} | "
            f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}"
        )

    Path("saved_models").mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "class_names": CLASS_NAMES,
    }, args.model_path)
    print(f"Model and scaler saved to {args.model_path}")


if __name__ == "__main__":
    main()
