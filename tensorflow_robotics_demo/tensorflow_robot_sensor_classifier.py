"""
TensorFlow Robotics Sensor Classifier Demo

This demo creates synthetic robot sensor data and trains a small neural network
to classify the robot state into:

0 = normal
1 = obstacle_near
2 = motor_overload

The goal is to demonstrate a simple TensorFlow/Keras workflow:
- create data
- build a neural network
- train the model
- evaluate accuracy
- test predictions
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def create_robot_sensor_data(samples_per_class=300, random_seed=42):
    """
    Create synthetic robot sensor data.

    Features:
    - distance_sensor: simulated distance to obstacle in cm
    - motor_current: simulated motor current in A
    - vibration: simulated vibration level
    - temperature: simulated motor temperature in Celsius
    """

    np.random.seed(random_seed)

    # Class 0: normal operation
    normal = np.column_stack([
        np.random.normal(80, 10, samples_per_class),   # distance_sensor
        np.random.normal(1.2, 0.2, samples_per_class),  # motor_current
        np.random.normal(0.2, 0.05, samples_per_class), # vibration
        np.random.normal(35, 3, samples_per_class),     # temperature
    ])
    normal_labels = np.zeros(samples_per_class)

    # Class 1: obstacle near
    obstacle_near = np.column_stack([
        np.random.normal(15, 4, samples_per_class),     # distance_sensor
        np.random.normal(1.4, 0.2, samples_per_class),  # motor_current
        np.random.normal(0.25, 0.06, samples_per_class),# vibration
        np.random.normal(36, 3, samples_per_class),     # temperature
    ])
    obstacle_labels = np.ones(samples_per_class)

    # Class 2: motor overload
    motor_overload = np.column_stack([
        np.random.normal(60, 12, samples_per_class),    # distance_sensor
        np.random.normal(3.2, 0.4, samples_per_class),  # motor_current
        np.random.normal(0.7, 0.12, samples_per_class), # vibration
        np.random.normal(65, 6, samples_per_class),     # temperature
    ])
    overload_labels = np.full(samples_per_class, 2)

    x = np.vstack([normal, obstacle_near, motor_overload])
    y = np.concatenate([normal_labels, obstacle_labels, overload_labels])

    # Shuffle dataset
    indices = np.random.permutation(len(x))
    x = x[indices]
    y = y[indices]

    return x.astype("float32"), y.astype("int32")


def normalize_data(x_train, x_test):
    """
    Normalize the data using training-set mean and standard deviation.
    This is important because features have different units and scales.
    """

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)

    x_train_normalized = (x_train - mean) / std
    x_test_normalized = (x_test - mean) / std

    return x_train_normalized, x_test_normalized, mean, std


def build_model(input_shape, number_of_classes):
    """
    Build a small neural network using TensorFlow/Keras.
    """

    model = keras.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(number_of_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    class_names = ["normal", "obstacle_near", "motor_overload"]

    print("Creating synthetic robot sensor dataset...")
    x, y = create_robot_sensor_data(samples_per_class=300)

    # Split manually: 80% training, 20% testing
    split_index = int(0.8 * len(x))
    x_train, x_test = x[:split_index], x[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    x_train, x_test, mean, std = normalize_data(x_train, x_test)

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")

    model = build_model(input_shape=4, number_of_classes=3)

    print("\nModel architecture:")
    model.summary()

    print("\nTraining model...")
    model.fit(
        x_train,
        y_train,
        epochs=30,
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )

    print("\nEvaluating model...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    print("\nTesting example predictions...")

    example_sensor_readings = np.array([
        [82, 1.1, 0.22, 34],  # expected normal
        [12, 1.3, 0.24, 35],  # expected obstacle_near
        [58, 3.5, 0.80, 70],  # expected motor_overload
    ], dtype="float32")

    example_sensor_readings_normalized = (example_sensor_readings - mean) / std

    predictions = model.predict(example_sensor_readings_normalized)

    for reading, prediction in zip(example_sensor_readings, predictions):
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)

        print("--------------------------------")
        print(f"Sensor reading: {reading}")
        print(f"Predicted state: {class_names[predicted_class]}")
        print(f"Confidence: {confidence:.2f}")

    model.save("robot_sensor_classifier_tensorflow.keras")
    print("\nModel saved as robot_sensor_classifier_tensorflow.keras")


if __name__ == "__main__":
    main()