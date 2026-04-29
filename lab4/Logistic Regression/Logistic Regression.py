from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(file_path):
    """Load Titanic training dataset."""
    data = pd.read_csv(file_path)
    return data


def prepare_features(data):
    """Select useful features and target variable."""

    "including these features"
    features = [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked"
    ]

    target = "Survived"

    x = data[features]
    y = data[target]

    return x, y


def build_model():
    """Build preprocessing pipeline and Logistic Regression model."""

    numeric_features = ["Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Pclass", "Sex", "Embarked"]

    "fill blanks"
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )
    "also fill blanks"
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )
    "use both transformers above"
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    "implement the preprocessor and classifier"
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )

    return model


def train_with_grid_search(model, x_train, y_train):
    """Train Logistic Regression with 4-fold cross-validation."""

    "we can change the parameter here"
    param_grid = [
        # liblinear: l1_ratio=0 behaves like L2, l1_ratio=1 like L1
        {
            "classifier__solver": ["liblinear"],
            "classifier__l1_ratio": [0, 1],
            "classifier__C": [1e-3, 1e-2, 1e-1, 1, 10, 100],
            "classifier__class_weight": [None, "balanced"],
            "classifier__max_iter": [1000, 3000]
        },
        # solvers that support only L2 or no regularization
        {
            "classifier__solver": ["lbfgs", "newton-cg", "newton-cholesky", "sag"],
            "classifier__l1_ratio": [0],
            "classifier__C": [1e-3, 1e-2, 1e-1, 1, 10, 100, np.inf],
            "classifier__class_weight": [None, "balanced"],
            "classifier__max_iter": [1000, 3000]
        },
        # saga: intermediate l1_ratio values approximate elastic-net
        {
            "classifier__solver": ["saga"],
            "classifier__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            "classifier__C": [1e-3, 1e-2, 1e-1, 1, 10, 100],
            "classifier__class_weight": [None, "balanced"],
            "classifier__max_iter": [3000, 5000]
        }
    ]

    "used 4-fold"
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=4,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(x_train, y_train)

    return grid_search


def evaluate_model(model, x_test, y_test):
    """Evaluate model on test set."""

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Test Accuracy:", accuracy)
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


def main():
    current_dir = Path(__file__).resolve().parent
    data_path = current_dir.parent / "Dataset" / "train.csv"
    data = load_data(data_path)

    x, y = prepare_features(data)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = build_model()

    grid_search = train_with_grid_search(model, x_train, y_train)

    print("Best Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-validation Accuracy:")
    print(grid_search.best_score_)

    print("\nTest Set Evaluation:")
    evaluate_model(grid_search.best_estimator_, x_test, y_test)


if __name__ == "__main__":
    main()