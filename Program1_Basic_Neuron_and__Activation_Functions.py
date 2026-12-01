# Program 1: Basic Neuron and Activation Functions
import numpy as np
import matplotlib.pyplot as plt

class Neuron:
    def __init__(self, input_size):
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand()

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, inputs):
        weighted_sum = np.dot(inputs, self.weights) + self.bias
        return self.sigmoid(weighted_sum)

# Basic neuron
input_size = 5
num_samples = 100
inputs = np.random.rand(num_samples, input_size)
neuron = Neuron(input_size)
outputs = np.array([neuron.forward(sample) for sample in inputs])
print("Neuron outputs:")
print(outputs)

# Activation functions
x = np.linspace(-10, 10, 200)
sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)
relu = np.maximum(0, x)
exp_x = np.exp(x - np.max(x))
softmax = exp_x / np.sum(exp_x)

plt.figure(figsize=(10, 6))
plt.plot(x, sigmoid, label="Sigmoid")
plt.plot(x, tanh, label="Tanh")
plt.plot(x, relu, label="ReLU")
plt.xlabel("Input")
plt.ylabel("Output")
plt.title("Activation Functions")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x, softmax, label="Softmax")
plt.title("Softmax Activation Function")
plt.xlabel("Input")
plt.ylabel("Output")
plt.legend()
plt.grid(True)
plt.show()
