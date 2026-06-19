import logging
from typing import Dict, List
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)

class ModelSelection:
    def __init__(self, models: List, hyperparams: Dict):
        self.models = models
        self.hyperparams = hyperparams

    def select_model(self, X_train: np.ndarray, y_train: np.ndarray) -> str:
        best_model = None
        best_score = 0
        for model in self.models:
            for hyperparam in self.hyperparams[model]:
                X_val, X_test, y_val, y_test = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
                model_instance = model(**hyperparam)
                model_instance.fit(X_val, y_val)
                y_pred = model_instance.predict(X_test)
                score = accuracy_score(y_test, y_pred)
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_hyperparam = hyperparam
        return best_model, best_hyperparam
