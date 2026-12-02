import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load the MNIST handwriting dataset
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Normalize pixel values
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# 3. Build the CNN model
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.25),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])

# 4. Compile and Train
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print("Training model...")
model.fit(x_train, y_train, epochs=5, batch_size=128, validation_data=(x_test, y_test))

# 5. Evaluate and save the model + accuracy metrics
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
model.save("handwriting_model.h5")

metrics = {
    "test_accuracy": float(test_accuracy),
    "test_loss": float(test_loss),
    "test_samples": int(len(x_test)),
}
Path("handwriting_model_metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"Model saved successfully as handwriting_model.h5! Test accuracy: {test_accuracy * 100:.2f}%")