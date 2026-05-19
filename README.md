# ai-trainer
## Introduction
The ai-trainer library provides a simple and efficient way to train and evaluate machine learning models. It includes features such as automated hyperparameter tuning, model selection, and performance metrics tracking.
## Installation
To install the ai-trainer library, run the following command:
```bash
pip install -e .
```
## Usage
### Model Selection
To select a model, use the `ModelSelector` class in the `model_selection.py` module:
```python
from ai_trainer.model_selection import ModelSelector

# Initialize the model selector
selector = ModelSelector()

# Select a model
model = selector.select_model('classification')
```
### Hyperparameter Tuning
To perform hyperparameter tuning, use the `HyperparameterTuner` class (coming soon):
```python
# from ai_trainer.hyperparameter_tuning import HyperparameterTuner
# 
# # Initialize the hyperparameter tuner
# tuner = HyperparameterTuner()
# 
# # Perform hyperparameter tuning
# tuner.tune_hyperparameters(model)
```
## Example Use Case
```python
from ai_trainer.model_selection import ModelSelector
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Load the iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the model selector
selector = ModelSelector()

# Select a model
model = selector.select_model('classification')

# Train the model
model.fit(X_train, y_train)

# Evaluate the model
accuracy = model.score(X_test, y_test)
print(f'Model accuracy: {accuracy:.2f}')
```
