from ai_trainer.model_selection import ModelSelection
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np

# Example usage of ModelSelection class
if __name__ == '__main__':
    models = [RandomForestClassifier, LogisticRegression]
    hyperparams = {
        RandomForestClassifier: [{'n_estimators': 100}, {'n_estimators': 200}],
        LogisticRegression: [{'C': 1}, {'C': 10}]
    }
    X = np.random.rand(100, 10)
    y = np.random.randint(0, 2, 100)
    selector = ModelSelection(models, hyperparams)
    best_model, best_hyperparam = selector.select_model(X, y)
    print(f'Best model: {best_model.__name__}')
    print(f'Best hyperparameters: {best_hyperparam}' )