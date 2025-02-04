import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model      
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator



# loading the data
(x_train, labels_train), (x_test, labels_test) = mnist.load_data()

# conversion to [0,1]
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255

# one hot encoding the labels
y_train = to_categorical(labels_train, 10)
y_test = to_categorical(labels_test, 10)

# reshaping data for dense
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

# reshaping data into 4d matrix
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

datagen = ImageDataGenerator(
    rotation_range=10,       # Rotate images randomly
    width_shift_range=0.1,   # Shift images left-right
    height_shift_range=0.1,  # Shift images up-down
    shear_range=0.1,         # Apply shearing
    zoom_range=0.1           # Zoom in and out
)

datagen.fit(x_train)

# defining model architecture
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

model.summary()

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

# Plot loss curve
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Evaluate Performance
score = model.evaluate(x_test, y_test, verbose=0)
print(f'Test loss: {score[0]:.4f}')
print(f'Test accuracy: {score[1]:.4f}')

# Save Model
model.save('mnist_cnn_advanced.h5')

