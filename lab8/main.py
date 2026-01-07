import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from keras import regularizers

def prepare_data():
    fm = tf.keras.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fm.load_data()
    train_images = train_images / 255.0
    test_images = test_images / 255.0
    return train_images, test_images, train_labels, test_labels

def build_dense_model():
    model = keras.Sequential()
    model.add(layers.Input(shape=(28,28,1)))
    model.add(layers.Flatten())
    
    model.add(layers.Dense(128, kernel_regularizer=regularizers.L2(0.0001)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.2))

    model.add(layers.Dense(64, kernel_regularizer=regularizers.L2(0.0001)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.2))

    model.add(layers.Dense(32, kernel_regularizer=regularizers.L2(0.0001)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.2))

    model.add(layers.Dense(10))

    model.compile(
        optimizer='adam',
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'],
    )

    return model

def build_convolutional_model():
    model = keras.Sequential()
    model.add(layers.Input(shape=(28, 28, 1)))

    # model.add(layers.RandomRotation(factor=0.05, fill_mode='constant', fill_value=0.0))
    # model.add(layers.RandomTranslation(height_factor=0.1, width_factor=0.1))

    model.add(layers.Conv2D(32, (3, 3), padding='same', use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D())

    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D())

    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D())

    model.add(layers.Flatten())
    model.add(layers.BatchNormalization())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10))

    model.compile(
        optimizer='adam',
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'],
    )

    return model

def eval_model(model):
    X_train, X_test, y_train, y_test = prepare_data()
    early_stop = keras.callbacks.EarlyStopping(
        monitor='loss',
        patience=5,
        restore_best_weights=True,
    )    
    model.fit(X_train, y_train, epochs=100, batch_size=64, callbacks=[early_stop])
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f'Test acc: {test_acc}')

def main():
    model = build_dense_model()
    model = eval_model(model)

if __name__=="__main__":
    main()