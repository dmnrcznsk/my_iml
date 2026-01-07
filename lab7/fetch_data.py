from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
import numpy as np

def get_data(random_state=50):
    wine = fetch_ucirepo(id=109)
    X = wine.data.features
    y = wine.data.targets
    X = np.array(X)
    y = np.array(y)
    return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)
