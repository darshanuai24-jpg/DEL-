# Program 5: Dropout, Gradient Clipping, Multitasking and Early Stopping
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# A) Dropout and Gradient Clipping
X, y = make_classification(
    n_samples=1000, n_features=20, n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def create_dropout_model(dropout_rate=0.2):
    return Sequential([
        Dense(64, input_shape=(X_train.shape[1],), activation="relu"),
        Dropout(dropout_rate),
        Dense(32, activation="relu"),
        Dropout(dropout_rate),
        Dense(1, activation="sigmoid")
    ])

dropout_model = create_dropout_model()
dropout_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
dropout_history = dropout_model.fit(
    X_train, y_train, epochs=50, batch_size=32,
    validation_data=(X_test, y_test), verbose=0
)

def create_gradient_clip_model(clip_norm=1.0):
    model = Sequential([
        Dense(64, input_shape=(X_train.shape[1],), activation="relu"),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=Adam(clipnorm=clip_norm),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

gradient_clip_model = create_gradient_clip_model()
gradient_clip_history = gradient_clip_model.fit(
    X_train, y_train, epochs=50, batch_size=32,
    validation_data=(X_test, y_test), verbose=0
)

plt.figure(figsize=(10, 6))
plt.plot(dropout_history.history["accuracy"], label="Dropout Training Accuracy")
plt.plot(dropout_history.history["val_accuracy"], label="Dropout Validation Accuracy")
plt.plot(gradient_clip_history.history["accuracy"], label="Gradient Clip Training Accuracy")
plt.plot(gradient_clip_history.history["val_accuracy"], label="Gradient Clip Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# B) Multitask learning and Early Stopping using MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# Secondary task: classify whether the digit's digit-sum parity is odd/even.
y_train_parity = np.array([int(str(int(label))[-1]) % 2 for label in y_train])
y_test_parity = np.array([int(str(int(label))[-1]) % 2 for label in y_test])

inputs = keras.Input(shape=(28, 28))
shared = layers.Flatten()(inputs)
shared = layers.Dense(128, activation="relu")(shared)
digit_output = layers.Dense(10, activation="softmax", name="digit")(shared)
parity_output = layers.Dense(1, activation="sigmoid", name="parity")(shared)

model = keras.Model(inputs=inputs, outputs=[digit_output, parity_output])
model.compile(
    optimizer="adam",
    loss={
        "digit": "sparse_categorical_crossentropy",
        "parity": "binary_crossentropy"
    },
    metrics={"digit": ["accuracy"], "parity": ["accuracy"]}
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

history = model.fit(
    x_train, {"digit": y_train, "parity": y_train_parity},
    epochs=20, validation_split=0.2, callbacks=[early_stopping]
)

print("Training stopped after", len(history.history["loss"]), "epochs")

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Multitask Model: Training and Validation Loss")
plt.legend()
plt.show()
