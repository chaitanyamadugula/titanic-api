from pathlib import Path
import joblib
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATS = ["pclass", "age", "fare"]
CATEGORICAL_FEATS = ["sex"]
TARGET = "survived"


def main() -> None:
    df = sns.load_dataset("titanic")
    df = df.dropna(subset=[TARGET]).copy()

    X = df[NUMERIC_FEATS + CATEGORICAL_FEATS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATS),
        ("cat", categorical_pipe, CATEGORICAL_FEATS),
    ])

    pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    print(classification_report(y_test, preds, digits=4))

    out_path = Path("models/titanic_v1.joblib")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_path)
    print(f"Saved pipeline to {out_path}")


if __name__ == "__main__":
    main()