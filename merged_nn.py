import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import h5py


# Load MNIST dataset
(x_mnist_train, y_mnist_train), (x_mnist_test, y_mnist_test) = mnist.load_data()

# Normalize to [0,1] and reshape to 28x28x1
x_mnist_train = x_mnist_train.astype('float32') / 255.0
x_mnist_test = x_mnist_test.astype('float32') / 255.0
x_mnist_train = x_mnist_train.reshape(-1, 28, 28, 1)
x_mnist_test = x_mnist_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
y_mnist_train = to_categorical(y_mnist_train, 10)
y_mnist_test = to_categorical(y_mnist_test, 10)


# Load EMNIST dataset (digits only)
emnist_train = pd.read_csv("emnist-digits-train.csv", delimiter=",")
emnist_test = pd.read_csv("emnist-digits-test.csv", delimiter=",")

# Extract images and labels
x_emnist_train = emnist_train.iloc[:, 1:].values.reshape(-1, 28, 28, 1) / 255.0
y_emnist_train = to_categorical(emnist_train.iloc[:, 0], 10)

x_emnist_test = emnist_test.iloc[:, 1:].values.reshape(-1, 28, 28, 1) / 255.0
y_emnist_test = to_categorical(emnist_test.iloc[:, 0], 10)


# Load the USPS dataset from the .h5 file
with h5py.File('usps.h5', 'r') as hf:
    x_usps_train = hf['train/data'][:]
    y_usps_train = hf['train/target'][:]
    x_usps_test = hf['test/data'][:]
    y_usps_test = hf['test/target'][:]

# Normalize the pixel values to [0, 1]
x_usps_train = x_usps_train.astype('float32') / 255.0
x_usps_test = x_usps_test.astype('float32') / 255.0

# Reshape images to 16x16 pixels with a single channel
x_usps_train = x_usps_train.reshape(-1, 16, 16, 1)
x_usps_test = x_usps_test.reshape(-1, 16, 16, 1)

# Convert labels to one-hot encoding
num_classes = 10
y_usps_train = tf.keras.utils.to_categorical(y_usps_train, num_classes)
y_usps_test = tf.keras.utils.to_categorical(y_usps_test, num_classes)

# Resize USPS images to 28x28
x_usps_train = np.array([cv2.resize(img, (28, 28)) for img in x_usps_train]).reshape(-1, 28, 28, 1)
x_usps_test = np.array([cv2.resize(img, (28, 28)) for img in x_usps_test]).reshape(-1, 28, 28, 1)


# Concatenate MNIST, EMNIST, and USPS datasets
x_train = np.concatenate((x_mnist_train, x_emnist_train, x_usps_train), axis=0)
y_train = np.concatenate((y_mnist_train, y_emnist_train, y_usps_train), axis=0)

x_test = np.concatenate((x_mnist_test, x_emnist_test, x_usps_test), axis=0)
y_test = np.concatenate((y_mnist_test, y_emnist_test, y_usps_test), axis=0)

print(f"Total training samples: {x_train.shape[0]}")
print(f"Total test samples: {x_test.shape[0]}")


datagen = ImageDataGenerator(
    rotation_range=10,      
    width_shift_range=0.1,  
    height_shift_range=0.1,  
    shear_range=0.1,         
    zoom_range=0.1           
)
datagen.fit(x_train)


# Define CNN model
# model = Sequential([
#     Conv2D(64, (3,3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001), input_shape=(28, 28, 1)),
#     BatchNormalization(),
#     MaxPooling2D(pool_size=(2, 2)),

#     Conv2D(128, (3,3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
#     BatchNormalization(),
#     MaxPooling2D(pool_size=(2, 2)),

#     Flatten(),
#     Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
#     Dropout(0.4),
#     Dense(10, activation='softmax')
# ])


model = Sequential([
    Conv2D(32, (3,3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001), input_shape=(28,28,1)),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(128, (3,3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.4),

    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.4),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Learning Rate Reduction on Plateau
lr_scheduler = ReduceLROnPlateau(monitor='val_accuracy', patience=5, factor=0.5, verbose=1)

# Early Stopping
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train Model for More Epochs
history = model.fit(datagen.flow(x_train, y_train, batch_size=128),
                    epochs=15, 
                    validation_data=(x_test, y_test),
                    callbacks=[lr_scheduler, early_stopping])


# Evaluate on MNIST
score_mnist = model.evaluate(x_mnist_test, y_mnist_test, verbose=0)
print(f'MNIST Test Accuracy: {score_mnist[1]}')

# Evaluate on EMNIST
score_emnist = model.evaluate(x_emnist_test, y_emnist_test, verbose=0)
print(f'EMNIST Test Accuracy: {score_emnist[1]}')

# Evaluate on USPS
score_usps = model.evaluate(x_usps_test, y_usps_test, verbose=0)
print(f'USPS Test Accuracy: {score_usps[1]}')


model.save('multi_dataset_digit_recognizer.h5')