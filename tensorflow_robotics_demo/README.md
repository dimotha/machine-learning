# TensorFlow Robotics Sensor Classifier Demo

This is a simple TensorFlow/Keras demo for a robotics-inspired machine learning problem.

The script creates synthetic robot sensor data and trains a small neural network to classify the robot state into one of the following states:

* `normal`
* `obstacle_near`
* `motor_overload`

## Features

Each sample contains four simulated sensor values:

* distance sensor reading
* motor current
* vibration level
* motor temperature

## Why this demo is useful

This project demonstrates a basic TensorFlow/Keras workflow:

* creating a synthetic dataset
* normalizing input data
* defining a neural network model
* training the model
* evaluating model accuracy
* making predictions on new sensor readings
* saving the trained model

## Project structure

```text
tensorflow_robotics_demo/
├── README.md
├── requirements.txt
├── tensorflow_robot_sensor_classifier.py
└── .gitignore
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the demo

```bash
python tensorflow_robot_sensor_classifier.py
```

## Expected output

The script prints:

* the model architecture
* the training progress
* the test accuracy
* example predictions for new sensor readings

Example output:

```text
Predicted state: normal
Predicted state: obstacle_near
Predicted state: motor_overload
```

The trained model is saved locally as:

```text
robot_sensor_classifier_tensorflow.keras
```

## Notes

The dataset is synthetic and is created only for demonstration purposes.

The goal of this project is to show a simple machine learning workflow relevant to robotics and sensor-based classification.
