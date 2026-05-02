import pandas as pd
import numpy as np
import optuna
import matplotlib.pyplot as plt
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# suppressing optuna logs because they clutter the output
optuna.logging.set_verbosity(optuna.logging.WARNING)

df = pd.read_csv("diabetes.csv")

print(df.head())
print("\nNull values:\n", df.isnull().sum())
print("\nDataset shape:", df.shape)

x = df.drop("Outcome", axis=1)
y = df["Outcome"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# keeping the param grid small so grid search doesn't take forever
param_grid = {
    "n_estimators": [50, 100, 200,300,500,600],
    "max_depth": [3, 5, 10,20,30,40,50],
    "min_samples_split": [2, 5,10,15,20]
}

print("\nRunning Grid Search CV...")
start = time.time()

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    n_jobs=-1
)
grid_search.fit(x_train, y_train)
grid_time = time.time() - start

grid_best_params = grid_search.best_params_
grid_accuracy = accuracy_score(y_test, grid_search.best_estimator_.predict(x_test))

print(f"Grid Search done in {grid_time:.2f}s")
print("Best params:", grid_best_params)
print("Test Accuracy:", round(grid_accuracy, 4))


# random search tries random combinations instead of all of them, so it's faster
param_dist = {
    "n_estimators": [50, 100, 200, 300,500,600],
    "max_depth": [3, 5, 10, 20,30,40,50],
    "min_samples_split": [2, 5, 10, 15,20]
}

print("\nRunning Random Search CV...")
start = time.time()

random_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_dist,
    n_iter=50,
    cv=3,
    random_state=42,
    n_jobs=-1
)
random_search.fit(x_train, y_train)
random_time = time.time() - start

random_best_params = random_search.best_params_
random_accuracy = accuracy_score(y_test, random_search.best_estimator_.predict(x_test))

print(f"Random Search done in {random_time:.2f}s")
print("Best params:", random_best_params)
print("Test Accuracy:", round(random_accuracy, 4))


# optuna is smarter - it learns from past trials and focuses on promising regions
def objective(trial):
    n_estimators = trial.suggest_int("n_estimators", 50, 800)
    max_depth = trial.suggest_int("max_depth", 3, 60)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )

    # using cross val score so optuna evaluates properly and doesn't just overfit to one split
    score = cross_val_score(model, x_train, y_train, cv=3, n_jobs=-1).mean()
    return score

print("\nRunning Optuna...")
start = time.time()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
# 20 trials is enough for this dataset - no need to run 200 here
study.optimize(objective, n_trials=200, n_jobs=-1)
optuna_time = time.time() - start

optuna_best_params = study.best_params
best_model = RandomForestClassifier(**optuna_best_params, random_state=42)
best_model.fit(x_train, y_train)
optuna_accuracy = accuracy_score(y_test, best_model.predict(x_test))

print(f"Optuna done in {optuna_time:.2f}s")
print("Best params:", optuna_best_params)
print("Test Accuracy:", round(optuna_accuracy, 4))


# optuna visualizations - same ones from before
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
    plot_contour,
    plot_slice
)

# shows how the best score improved over each trial
plot_optimization_history(study).show()

# shows the relationship between hyperparameters and the objective score
plot_parallel_coordinate(study).show()

# shows how each hyperparameter individually affects the score
plot_slice(study).show()

# shows interaction between two hyperparameters at a time
plot_contour(study).show()

# tells us which hyperparameter had the most impact
plot_param_importances(study).show()


# final comparison bar chart
methods = ["Grid Search CV", "Random Search CV", "Optuna (TPE)"]
accuracies = [grid_accuracy, random_accuracy, optuna_accuracy]
times = [grid_time, random_time, optuna_time]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Hyperparameter Tuning - Method Comparison", fontsize=14, fontweight="bold")

# accuracy comparison
bars1 = axes[0].bar(methods, accuracies, color=["#4C72B0", "#DD8452", "#55A868"], width=0.5)
axes[0].set_title("Test Accuracy")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0.7, 1.0)
for bar, val in zip(bars1, accuracies):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=10)

# time comparison
bars2 = axes[1].bar(methods, times, color=["#4C72B0", "#DD8452", "#55A868"], width=0.5)
axes[1].set_title("Time Taken (seconds)")
axes[1].set_ylabel("Seconds")
for bar, val in zip(bars2, times):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f"{val:.2f}s", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("comparison_chart.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nComparison chart saved as comparison_chart.png")