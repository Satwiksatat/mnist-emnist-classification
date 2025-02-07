import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# Load the trained model
model = load_model("../uumulti_dataset_digit_recognizer.h5")

# Load EMNIST Digits test dataset
emnist_test = pd.read_csv("emnist-digits-test.csv", delimiter=",")

# Separate features and labels
x_test = emnist_test.iloc[:, 1:].values  # Pixel values
y_test = emnist_test.iloc[:, 0].values   # Labels

# Normalize pixel values to range [0,1]
x_test = x_test.astype("float32") / 255.0

# Reshape to match model input (28x28 grayscale images)
x_test = x_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
num_classes = 10
y_test_onehot = to_categorical(y_test, num_classes)

# Evaluate the model on EMNIST test set
test_loss, test_accuracy = model.evaluate(x_test, y_test_onehot, verbose=1)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4%}")

# Predict some random samples
num_samples = 5
random_indices = np.random.choice(len(x_test), num_samples, replace=False)
sample_images = x_test[random_indices]
sample_labels = y_test[random_indices]

# Make predictions
predictions = model.predict(sample_images)
predicted_labels = np.argmax(predictions, axis=1)

# Plot the results
plt.figure(figsize=(10, 3))
for i in range(num_samples):
    plt.subplot(1, num_samples, i+1)
    plt.imshow(sample_images[i].reshape(28, 28), cmap="gray")
    plt.title(f"Pred: {predicted_labels[i]}\nTrue: {sample_labels[i]}")
    plt.axis("off")
plt.show()