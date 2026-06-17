# PyTorch Robotics Sensor Classifier

A simple PyTorch demo project for classifying robotic motion states from synthetic IMU-style sensor data.

This project is designed to connect machine learning with robotics and mechatronics. It uses generated accelerometer and gyroscope data to classify four robot states:

- Normal motion
- Vibration fault
- Collision event
- Sensor noise

Unlike a generic image classifier, this project is closer to robotics, UAVs, mobile robots, manipulators, vibration monitoring, and embedded sensing. It demonstrates how PyTorch can be used with sensor data rather than only images.

## What this project demonstrates

- Synthetic robotics dataset generation
- IMU-like accelerometer and gyroscope signals
- Tabular data preprocessing
- Train/test split
- Feature scaling with `StandardScaler`
- PyTorch `TensorDataset` and `DataLoader`
- Feedforward neural network / MLP
- Training loop with backpropagation
- Model evaluation
- Saving model weights and preprocessing parameters
- Running inference from command-line sensor values

## Project structure

```text
pytorch-robotics-sensor-classifier/
├── README.md
├── requirements.txt
├── generate_dataset.py
├── dataset.py
├── model.py
├── train.py
├── predict.py
└── .gitignore
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Step 1: Generate the dataset

```bash
python generate_dataset.py
```

This creates:

```text
data/robotics_sensor_data.csv
```

Each row contains:

```text
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, label, class_name
```

## Step 2: Train the model

```bash
python train.py --epochs 30
```

The trained model will be saved to:

```text
saved_models/sensor_classifier.pth
```

## Step 3: Run prediction

Example for normal motion:

```bash
python predict.py --acc-x 0.1 --acc-y 0.0 --acc-z 9.8 --gyro-x 0.01 --gyro-y 0.02 --gyro-z 0.01
```

Example for a possible collision event:

```bash
python predict.py --acc-x 6.0 --acc-y -4.0 --acc-z 14.0 --gyro-x 1.2 --gyro-y -0.8 --gyro-z 0.5
```

## Machine learning idea

The model receives six input features:

```text
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
```

It outputs four class scores. The class with the highest score is selected as the predicted robot state.


## Notes

This is a demo project for learning and portfolio presentation. The generated data is synthetic, but the structure follows a realistic robotics machine learning workflow.
