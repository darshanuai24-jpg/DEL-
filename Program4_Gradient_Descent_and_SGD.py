# Program 4: Gradient Descent and Stochastic Gradient Descent
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD

iris_data = load_iris()
X = iris_data.data
y = iris_data.target.reshape(-1, 1)

# One-hot encode target variable (compatible with current scikit-learn)
try:
    encoder = OneHotEncoder(sparse_output=False)
except TypeError:
    encoder = OneHotEncoder(sparse=False)
y_onehot = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def create_model():
    return Sequential([
        Dense(64, input_shape=(X_train_scaled.shape[1],), activation="relu"),
        Dense(32, activation="relu"),
        Dense(3, activation="softmax")
    ])

# Batch Gradient Descent: batch_size is the full training set
gd_model = create_model()
gd_model.compile(
    optimizer=SGD(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
gd_history = gd_model.fit(
    X_train_scaled, y_train, epochs=50, batch_size=len(X_train_scaled),
    validation_data=(X_test_scaled, y_test), verbose=0
)

# Stochastic Gradient Descent: batch_size=1
sgd_model = create_model()
sgd_model.compile(
    optimizer=SGD(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
sgd_history = sgd_model.fit(
    X_train_scaled, y_train, epochs=50, batch_size=1,
    validation_data=(X_test_scaled, y_test), verbose=0
)

for metric, title, ylabel in [
    ("loss", "Training and Validation Loss", "Loss"),
    ("accuracy", "Training and Validation Accuracy", "Accuracy")
]:
    plt.figure(figsize=(10, 6))
    plt.plot(gd_history.history[metric], label=f"Train {metric} (GD)")
    plt.plot(gd_history.history[f"val_{metric}"], label=f"Validation {metric} (GD)")
    plt.plot(sgd_history.history[metric], label=f"Train {metric} (SGD)")
    plt.plot(sgd_history.history[f"val_{metric}"], label=f"Validation {metric} (SGD)")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.show()
