from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler

def prep_data():
    data = load_breast_cancer()
    X, y = data.data, data.target
    y = 1 - y    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.fit_transform(X_test)
    return X_train, X_test, y_train, y_test

def create_model():
    model = keras.Sequential([
        layers.Input(shape=(30,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    return model

def compile_model(model):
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
    model = create_model()
    model = compile_model(model)
    history, loss, acc = train_and_eval_model(model)
    print(loss, acc)

if __name__=="__main__":
    main()