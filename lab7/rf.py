from fetch_data import get_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def build_model(n_estimators=100):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=50, n_jobs=-1)
    return model

def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model 

def eval_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    print(report)

def main():
    X_train, X_test, y_train, y_test = get_data()
    model = build_model(n_estimators=100)
    model = train_model(model, X_train, y_train)
    eval_model(model, X_test, y_test)

if __name__=="__main__":
    main()    