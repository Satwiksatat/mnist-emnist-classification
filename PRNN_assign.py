import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout, BatchNormalization, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.utils import to_categorical
import random
import tensorflow as tf
from tensorflow.keras.models import load_model

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Before performing the steps, we need to load the MNIST dataset.
(x_train, labels_train), (x_test, labels_test) = mnist.load_data()

# The MNIST images are stored in the form of integers with values in the range [0,255]. 
# Hence, let's convert to floating-point numbers in the range [0,1]
x_train = x_train.astype('float32') 
x_test = x_test.astype('float32') 
x_train /= 255
x_test /= 255

# The category labels are in the form of integers 0 to 9.
# Hence, we need to use one hot encoding.
y_train = to_categorical(labels_train, 10)
y_test = to_categorical(labels_test, 10)

# Since the data is to be used in dense layer, we need to reshape it into a matrix.
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

# Since the data is to be used as input to a convolutional layer, we need to reshape it into a four-dimensional matrix.
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

# This part of the code performs data augmentation on the training set to artificially increase the various parameters of the dataset by applying random transformations. 
# This helps the model generalize better and avoid overfitting
data_augmenter = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    zoom_range=0.1,
    height_shift_range=0.1,
    
)
data_augmenter.fit(x_train)

# This code signifies building an improved CNN Model by using Method 2 where the vairable name used for one layer can be reused (overwritten) by another layer.
inputs = Input(shape=x_train.shape[1:])
# First convolutional block
x = Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same')(inputs)
x = BatchNormalization()(x)
x = Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPool2D(pool_size=(2, 2))(x)
x = Dropout(0.25)(x)

# Second convolutional block
x = Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPool2D(pool_size=(2, 2))(x)
x = Dropout(0.3)(x)

# Third convolutional block
x = Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPool2D(pool_size=(2, 2))(x)
x = Dropout(0.4)(x)

# Fully connected layers
x = Flatten()(x)
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

# Output layer
outputs = Dense(10, activation='softmax')(x)
final = Model(inputs=inputs, outputs=outputs)

# Code to display the summary
final.summary()

# The below code compiles the model
final.compile(optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy'])

# The code below implements early stopping to prevent overfitting and adjust learning rate when validation loss stagnates
stop_early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_learning_rate = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001)

# This code is responsible to train the model.
training = final.fit(data_augmenter.flow(x_train, y_train, batch_size=128),
                  validation_data=(x_test, y_test),
                  epochs=30,
                  callbacks=[stop_early, reduce_learning_rate])

# Now, test the model.
testing_loss, testing_accuracy = final.evaluate(x_test, y_test)
print('Test accuracy:', testing_accuracy)

# Moreover, calculate the misclassification rate.
outputs = final.predict(x_test)
labels_predicted = np.argmax(outputs, axis=1)
misclassified = sum(labels_predicted != labels_test)
print('Percentage misclassified = ', 100 * misclassified / labels_test.size)

# Below code provides an overview of the training history via a plot.
plt.figure(figsize=(12, 6))
plt.plot(training.history['accuracy'], label='Training Accuracy')
plt.plot(training.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Below code provides an overview of the first 10 images in a plot.
plt.figure(figsize=(12, 6))
for i in range(10):
    axis = plt.subplot(2, 10, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(labels_test[i])
    axis.axis('off')
    output = final.predict(x_test[i:i + 1])
    axis = plt.subplot(2, 10, 10 + i + 1)
    plt.bar(np.arange(10), output[0])
    plt.title(np.argmax(output))
plt.show()

# Code to save the code in .h5 file format
final.save("PRNN_assign.h5")
final=load_model("PRNN_assign.h5")