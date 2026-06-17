"""Predict robot motion state from one set of sensor readings."""

import argparse

import numpy as np
import torch

from model import SensorClassifier


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser(description="Predict robotics sensor class")
    parser.add_argument("--model-path", default="saved_models/sensor_classifier.pth")
    parser.add_argument("--acc-x", type=float, required=True)
    parser.add_argument("--acc-y", type=float, required=True)
    parser.add_argument("--acc-z", type=float, required=True)
    parser.add_argument("--gyro-x", type=float, required=True)
    parser.add_argument("--gyro-y", type=float, required=True)
    parser.add_argument("--gyro-z", type=float, required=True)
    args = parser.parse_args()

    device = get_device()
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)

    model = SensorClassifier(input_features=6, num_classes=4).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    raw_features = np.array([[
        args.acc_x,
        args.acc_y,
        args.acc_z,
        args.gyro_x,
        args.gyro_y,
        args.gyro_z,
    ]])

    scaled_features = (raw_features - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
    input_tensor = torch.tensor(scaled_features, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    class_names = checkpoint["class_names"]
    predicted_class = class_names[predicted_idx.item()]
    print(f"Prediction: {predicted_class} ({confidence.item() * 100:.2f}% confidence)")


if __name__ == "__main__":
    main()
