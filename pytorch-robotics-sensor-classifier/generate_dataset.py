"""Generate a synthetic robotics sensor dataset.

The dataset simulates simple IMU-like measurements from a robot:
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z

The goal is to classify four motion states:
0 - normal_motion
1 - vibration_fault
2 - collision_event
3 - sensor_noise
"""

from pathlib import Path

import numpy as np
import pandas as pd


CLASS_NAMES = {
    0: "normal_motion",
    1: "vibration_fault",
    2: "collision_event",
    3: "sensor_noise",
}


def generate_samples(samples_per_class: int = 1000, random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    rows = []

    for label, class_name in CLASS_NAMES.items():
        for _ in range(samples_per_class):
            if class_name == "normal_motion":
                acc = rng.normal(loc=[0.0, 0.0, 9.81], scale=[0.15, 0.15, 0.20])
                gyro = rng.normal(loc=[0.0, 0.0, 0.0], scale=[0.03, 0.03, 0.03])

            elif class_name == "vibration_fault":
                acc = rng.normal(loc=[0.0, 0.0, 9.81], scale=[1.20, 1.20, 1.50])
                gyro = rng.normal(loc=[0.0, 0.0, 0.0], scale=[0.40, 0.40, 0.40])

            elif class_name == "collision_event":
                impact_direction = rng.choice([-1.0, 1.0], size=3)
                acc = rng.normal(loc=[0.0, 0.0, 9.81], scale=[0.3, 0.3, 0.4])
                acc += impact_direction * rng.uniform(3.0, 8.0, size=3)
                gyro = rng.normal(loc=[0.0, 0.0, 0.0], scale=[0.8, 0.8, 0.8])

            elif class_name == "sensor_noise":
                acc = rng.uniform(low=-12.0, high=12.0, size=3)
                gyro = rng.uniform(low=-3.0, high=3.0, size=3)

            rows.append({
                "acc_x": acc[0],
                "acc_y": acc[1],
                "acc_z": acc[2],
                "gyro_x": gyro[0],
                "gyro_y": gyro[1],
                "gyro_z": gyro[2],
                "label": label,
                "class_name": class_name,
            })

    return pd.DataFrame(rows)


def main() -> None:
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_samples(samples_per_class=1000)
    output_path = output_dir / "robotics_sensor_data.csv"
    dataset.to_csv(output_path, index=False)

    print(f"Generated dataset with {len(dataset)} rows")
    print(f"Saved to {output_path}")
    print(dataset.head())


if __name__ == "__main__":
    main()
