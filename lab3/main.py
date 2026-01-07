from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

RNG = np.random.RandomState(50)

imputers = {
    'None': None,
    'Mean': SimpleImputer(strategy='mean'),
    'KNN': KNNImputer(),
    'Mice': IterativeImputer(random_state=RNG, max_iter=20)
}

def get_data_as_x_y():
    data = load_diabetes()
    X, y = data.data, data.target
    return X, y

def split_to_train_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)
    return X_train, X_test, y_train, y_test

def simulate_missing_values(X):
    X_missing = X.copy()
    missing_mask = RNG.rand(*X.shape) < 0.1
    X_missing[missing_mask] = np.nan
    return X_missing

def impute_values(X_missing_train, X_missing_test, imputer):
    imputer.fit(X_missing_train)

    X_train_imputed = imputer.transform(X_missing_train)
    X_test_imputed = imputer.transform(X_missing_test)
    return X_train_imputed, X_test_imputed

def train_and_eval_model(imputers):
    X, y = get_data_as_x_y()
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=50
)

    X_missing_train = simulate_missing_values(X_train)
    X_missing_test  = simulate_missing_values(X_test)

    for name, imputer in imputers.items():
        model = LinearRegression()
        if imputer is None:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            X_train_imputed, X_test_imputed = impute_values(X_missing_train, X_missing_test, imputer)
            model.fit(X_train_imputed, y_train)
            y_pred = model.predict(X_test_imputed)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"MSE (Błąd): {mse:.2f}")     # Im mniej tym lepiej
        print(f"R2 Score:   {r2:.4f}\n")    # Im bliżej 1.0 tym lepiej

def main():
    train_and_eval_model(imputers)

if __name__=="__main__":
    main()