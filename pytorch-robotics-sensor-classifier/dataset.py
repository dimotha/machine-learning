"""Dataset utilities for robotics sensor data."""

from typing import Tuple

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


FEATURE_COLUMNS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
CLASS_NAMES = ["normal_motion", "vibration_fault", "collision_event", "sensor_noise"]


def load_sensor_data(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(csv_path)
    features = data[FEATURE_COLUMNS]
    labels = data["label"]
    return features, labels


def create_dataloaders(
    csv_path: str,
    batch_size: int = 64,
    test_size: float = 0.2,
    random_seed: int = 42,
):
    """Create train/test DataLoaders from the CSV dataset."""

    features, labels = load_sensor_data(csv_path)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    train_dataset = TensorDataset(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(y_train.to_numpy(), dtype=torch.long),
    )

    test_dataset = TensorDataset(
        torch.tensor(x_test_scaled, dtype=torch.float32),
        torch.tensor(y_test.to_numpy(), dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, scaler
