from fetch_data import get_data
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import numpy as np
from keras.regularizers import L2

def create_model(normalization_layer):
    model = keras.Sequential()
    model.add(layers.Input(shape=(13,)))
    model.add(layers.Dense(units=16, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dense(units=8, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dense(units=3, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    return model

def build_model():
    pass

def main():
    X_train, X_test, y_train, y_test = get_data()
    
    y_train = y_train - 1
    y_test = y_test - 1

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    normalizer = layers.Normalization(axis=-1)
    normalizer.adapt(X_train)

    early_stop = keras.callbacks.EarlyStopping(
        monitor='loss',
        patience=5,
        restore_best_weights=True,
    )

    model = create_model(normalizer)
    model.fit(X_train, y_train, batch_size=16, epochs=100,  callbacks=[early_stop])
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    report = classification_report(y_test, y_pred)
    print(report)

if __name__=="__main__":
    main()