from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
import keras_tuner

def prep_data():
    data = load_breast_cancer()
    X, y = data.data, data.target
    y = 1 - y    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test

def build_model(hp):
    model = keras.Sequential()
    model.add(
        layers.Dense(
            units=hp.Int('units', min_value=8, max_value=128, step=8),
            activation='relu',
            input_shape=(30,)
        )
    )
    model.add(
        layers.Dense(
            units=hp.Int('units', min_value=8, max_value=128, step=8),
            activation='relu',
        )
    )
    model.add(layers.Dense(1, activation='sigmoid'))
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['recall']
    )
    return model


def train_and_eval_model(model):
    X_train, X_test, y_train, y_test = prep_data()
    history = model.fit(X_train, y_train, batch_size=16, epochs=20)
    loss, accuracy = model.evaluate(X_test, y_test)
    return history, loss, accuracy

def main():
    X_train, X_test, y_train, y_test = prep_data()
    model = build_model(keras_tuner.HyperParameters())
    
    tuner = keras_tuner.RandomSearch(
    hypermodel=build_model,
    objective="val_recall",
    max_trials=10,
    executions_per_trial=2,
    overwrite=True,
    directory="my_dir",
    project_name="helloworld",
)

    tuner.search(
        X_train, y_train, 
        epochs=10, 
        validation_data=(X_test, y_test),
        verbose=1
    )

    
    best_hps = tuner.get_best_hyperparameters()[0]
    best_model = tuner.hypermodel.build(best_hps)
    history = best_model.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test))
    y_pred_probs = best_model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype('int32')
    print(classification_report(y_test, y_pred))

    
if __name__=="__main__":
    main()