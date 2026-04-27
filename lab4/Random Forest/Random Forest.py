from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_data(file_path):
    """Load Titanic training dataset."""
    data = pd.read_csv(file_path)
    return data


def prepare_features(data):
    """Select useful features and target variable."""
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
    """Build preprocessing pipeline and Random Forest model."""

    numeric_features = ["Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Pclass", "Sex", "Embarked"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    return model


def train_with_grid_search(model, x_train, y_train):
    """Train Random Forest with 4-fold cross-validation."""

    "number of trees, maxmium of depth, The minimum number of samples required to allow further splitting, The minimum number of samples contained in a leaf node"
    param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }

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
    """Evaluate model on the test set."""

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

    "stratify=y Ensure that the class ratio in the training and test sets is close to that in the original data"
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