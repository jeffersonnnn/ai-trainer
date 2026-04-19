from typing import Dict, List
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class ModelSelector:
    def __init__(self, models: Dict[str, object]) -> None:
        self.models = models

    def select_best_model(self, X: List[List[float]], y: List[float]) -> str:
        best_model_name = ""
        best_model_score = 0.0

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        for model_name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)

            if score > best_model_score:
                best_model_name = model_name
                best_model_score = score

        return best_model_name
