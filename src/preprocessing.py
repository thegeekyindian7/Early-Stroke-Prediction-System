import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_dataframe(df):
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    return df


def split_features_target(df):
    X = df.drop("stroke", axis=1)
    y = df["stroke"]
    return X, y


def train_test_data_split(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def build_preprocessing_pipeline(X):
    numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = X.select_dtypes(include=["object"]).columns

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])
    return preprocessor


def prepare_data(data_path):
    df = load_data(data_path)
    df = preprocess_dataframe(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_data_split(X, y)
    preprocessor = build_preprocessing_pipeline(X)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor