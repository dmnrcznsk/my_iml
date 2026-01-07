import tensorflow_datasets as tfds
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner

def prepare_data():
    ds_train = tfds.load('beans', split='train', shuffle_files=True, as_supervised=True)
    ds_val = tfds.load('beans', split='validation', shuffle_files=False, as_supervised=True)
    ds_test = tfds.load('beans', split='test', shuffle_files=False, as_supervised=True)     
    return ds_train, ds_val, ds_test
    
def convert_to_nparray(ds, image_size):
    X = []
    y = []
    for image, label in ds:
        image = tf.image.resize(image, (image_size, image_size))
        X.append(image)
        y.append(label.numpy())

    return np.array(X), np.array(y)

def create_model(units, dropout, dropout_value, lr):
    init = tf.keras.initializers.HeNormal()

    model = keras.Sequential()
    model.add(layers.Input(shape=(128, 128, 3)))
    model.add(layers.Rescaling(1./255))
    model.add(layers.Flatten())
    model.add(layers.Dense(units=units, activation='relu', kernel_initializer=init))
    if dropout:
        model.add(layers.Dropout(rate=dropout_value))
    model.add(layers.Dense(units=units, activation='relu', kernel_initializer=init))
    if dropout:
        model.add(layers.Dropout(rate=dropout_value))
    model.add(layers.Dense(units=units, activation='relu', kernel_initializer=init))
    if dropout:
        model.add(layers.Dropout(rate=dropout_value))
    model.add(layers.Dense(3, activation='softmax'))

    optimizer = keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def build_model(hp):
    units = hp.Int("units", min_value=32, max_value=512, step=32)
    dropout = hp.Boolean("dropout")
    dropout_value = hp.Float("dropout_value", min_value=0, max_value=0.3, step=0.1)
    lr = hp.Float("lr", min_value=1e-4, max_value=1e-2, sampling='log')
    model = create_model(
        units=units, dropout=dropout, dropout_value=dropout_value, lr=lr
    )
    return model

def main():
    ds_train, ds_val, ds_test = prepare_data()
    X_train, y_train = convert_to_nparray(ds_train, 128)
    X_val, y_val = convert_to_nparray(ds_val, 128)
    X_test, y_test = convert_to_nparray(ds_test, 128)

    tuner = keras_tuner.RandomSearch(
        hypermodel=build_model,
        objective='val_loss',
        max_trials=20,
        executions_per_trial=1,
        overwrite=True,
        directory='./',
        project_name='beans',
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    tuner.search(X_train, y_train, epochs=50, validation_data=(X_val, y_val), callbacks=[early_stop])

    best_hps = tuner.get_best_hyperparameters()[0]
    best_model = tuner.hypermodel.build(best_hps)
    history = best_model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_val, y_val), callbacks=[early_stop])
    y_pred_probs = best_model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    print(classification_report(y_test, y_pred))

if __name__=="__main__":
    main()