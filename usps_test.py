import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from tensorflow.keras.models import load_model

# Load USPS dataset
usps = fetch_openml('usps', version=2)
X = usps.data.values.astype(np.float32)  # Shape: (9298, 256)
y = usps.target.values.astype(np.int64) - 1  # Adjust labels to 0-9

# Reshape to 16x16 images
X_reshaped = X.reshape(-1, 16, 16)


# Pad images to 28x28 (add 6 pixels to each side)
X_padded = np.pad(X_reshaped, ((0, 0), (6, 6), (6, 6)), mode='constant', constant_values=0)




# Load your MNIST-trained model
model = load_model('k24012309_PRNN_CW1_tf212.h5')

# Predict on padded USPS data
predictions = model.predict(X_padded)

# Display predictions
def display_predictions(X, predictions, y, num_samples=10):
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i, ax in enumerate(axes):
        ax.imshow(X[i].squeeze(), cmap='gray')  # Remove channel dim for display
        ax.set_title(f"Predicted: {np.argmax(predictions[i])}\nLabel: {y[i]}")
        ax.axis('off')
    plt.show()

display_predictions(X_padded, predictions, y, num_samples=10)