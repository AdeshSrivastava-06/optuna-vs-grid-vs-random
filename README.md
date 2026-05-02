# Hyperparameter Tuning using GridSearchCV, RandomSearchCV and Optuna

This project focuses on improving machine learning model performance by selecting the best hyperparameters. While choosing the right algorithm is important, selecting the correct values of hyperparameters plays a major role in achieving higher accuracy.

The goal of this project is to compare three popular hyperparameter tuning techniques and understand their performance in terms of accuracy and computational efficiency.

## Methods Used

### 1. GridSearchCV
Grid Search tries all possible combinations of hyperparameters provided in a predefined grid.

For example, if there are two hyperparameters and each has three possible values, then Grid Search will evaluate all nine combinations. This approach guarantees finding the best combination from the given set but is computationally expensive and time-consuming.

### 2. RandomSearchCV
Random Search does not try all combinations. Instead, it randomly selects a fixed number of combinations from the parameter space.

This makes it faster than Grid Search. However, since it samples randomly, it may miss the best possible combination.

### 3. Optuna
Optuna is an advanced hyperparameter tuning framework based on Bayesian Optimization.

It learns from previous trials and focuses on promising regions of the search space. Unlike Grid and Random Search, it uses past results to guide future searches, making it more efficient and effective.

## Key Concepts in Optuna

### Study
A study represents the entire optimization process. It manages all trials and keeps track of the best results.

### Trial
A trial is a single run of the optimization process where a specific set of hyperparameters is tested.

### Trial Parameters
These are the hyperparameter values selected for a particular trial.

### Objective Function
The objective function is the function that Optuna tries to optimize. It takes hyperparameters as input and returns a performance metric such as accuracy.

### Sampler
The sampler decides which hyperparameters to try next. Optuna uses the Tree-structured Parzen Estimator by default, which selects better values based on previous trials.

## Conclusion

Grid Search is exhaustive but slow. Random Search is faster but less reliable. Optuna provides a smarter and more efficient approach by learning from previous results and focusing on better regions of the search space.

This project demonstrates how different tuning methods impact model performance and highlights the importance of hyperparameter optimization in machine learning.