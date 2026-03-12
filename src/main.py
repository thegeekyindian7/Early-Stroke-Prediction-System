import pickle
from pathlib import Path
from preprocessing import prepare_data
from methods import apply_smote, get_class_weights

from models import (
    train_logistic_regression,
    train_random_forest,
    train_balanced_random_forest,
    train_xgboost_weighted,
    train_xgboost_smote
)

from eval import (
    evaluate_model,
    save_results,
    plot_roc_curve,
    plot_pr_curve,
    tune_threshold,
    plot_confusion_matrix
)

MODELS_DIR = Path("artifacts/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def run_experiment(model, model_name, X_test, y_test, results):
    results_model, y_prob,y_pred = evaluate_model(
        model,
        X_test,
        y_test,
        model_name
    )
    plot_confusion_matrix(y_test, y_pred, model_name)
    plot_roc_curve(y_test, y_prob, model_name)
    plot_pr_curve(y_test, y_prob, model_name)
    tune_threshold(y_test, y_prob)
    results.append(results_model)

def main():
    print("Starting pipeline...")
    data_path = "data/stroke_data.csv"
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(data_path)
    ARTIFACTS_DIR = Path("artifacts")
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    with open(ARTIFACTS_DIR / "preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
    class_weights = get_class_weights(y_train)
    results = []

    logreg = train_logistic_regression(X_train, y_train, class_weights)
    with open(MODELS_DIR / "logistic_regression.pkl", "wb") as f:
        pickle.dump(logreg, f)
    run_experiment(
        logreg,
        "Logistic Regression",
        X_test,
        y_test,
        results
    )

    rf = train_random_forest(X_train, y_train, class_weights)
    with open(MODELS_DIR / "random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)
    run_experiment(
        rf,
        "Random Forest",
        X_test,
        y_test,
        results
    )

    brf = train_balanced_random_forest(X_train, y_train)
    with open(MODELS_DIR / "balanced_random_forest.pkl", "wb") as f:
        pickle.dump(brf, f)
    run_experiment(
        brf,
        "Balanced Random Forest",
        X_test,
        y_test,
        results
    )

    xgb_weighted = train_xgboost_weighted(X_train, y_train)
    with open(MODELS_DIR / "xgboost_weighted.pkl", "wb") as f:
        pickle.dump(xgb_weighted, f)
    run_experiment(
        xgb_weighted,
        "XGBoost Weighted",
        X_test,
        y_test,
        results
    )

    X_smote, y_smote = apply_smote(X_train, y_train)
    xgb_smote = train_xgboost_smote(X_smote, y_smote)
    with open(MODELS_DIR / "xgboost_smote.pkl", "wb") as f:
        pickle.dump(xgb_smote, f)
    run_experiment(
        xgb_smote,
        "XGBoost SMOTE",
        X_test,
        y_test,
        results
    )

    save_results(results)

if __name__ == "__main__":
    main()