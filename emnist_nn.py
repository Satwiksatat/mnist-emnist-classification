import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model      
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# loading the data
train = pd.read_csv("emnist-balanced-train.csv",delimiter = ',')
test = pd.read_csv("emnist-balanced-test.csv", delimiter = ',')
x_train = train.iloc[:,1:]
labels_train = train.iloc[:,0]
del train

x_test = test.iloc[:,1:]
labels_test = test.iloc[:,0]
del test

# reshaping data into 4d matrix
x_train = np.asarray(x_train)
x_test = np.asarray(x_test)
print(x_train.shape)

num_classes = labels_train.nunique()

# conversion to [0,1]
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255

# one hot encoding the labels
y_train = to_categorical(labels_train, num_classes)
y_test = to_categorical(labels_test, num_classes)

x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

# partition to train and val
x_train, x_test, y_train, y_test = train_test_split(x_train, y_train, test_size= 0.10, random_state=7)

# defining model architecture
model = Sequential([
    Conv2D(filters=32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(47, activation='softmax')
])

# compiling the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# training the model
history = model.fit(x_train, y_train, batch_size=128, epochs=15, validation_data=(x_test, y_test))

# cost function 
plt.figure()
plt.plot(history.history['loss'], label='training loss')
plt.plot(history.history['val_loss'], label='validation loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend

# evaluating the model
score = model.evaluate(x_test, y_test, verbose=0)
print(f'Test loss: {score[0]}')
print(f'Test accuracy: {score[1]}')

# saving the model
model.save('emnist_cnn_model.h5')

