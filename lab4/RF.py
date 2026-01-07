from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def prep_data():
    data = load_breast_cancer()
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=0.2, random_state=50, stratify=y)

def create_and_eval_rf():
    X_train, X_test, y_train, y_test = prep_data()
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    print(report)

def main():
    create_and_eval_rf()

if __name__=="__main__":
    main()