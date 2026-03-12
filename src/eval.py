import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay
)

os.makedirs("results", exist_ok=True)

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print("\n==========================")
    print("Model:", model_name)
    print("==========================")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", roc_auc)
    print("PR-AUC:", pr_auc)

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    results = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }
    return results, y_prob, y_pred

def plot_confusion_matrix(y_test, y_pred, model_name):
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {model_name}")
    filename = f"results/{model_name.replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(filename)
    plt.close()


def plot_roc_curve(y_test, y_prob, model_name):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=model_name)
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    filename = f"results/{model_name.replace(' ', '_')}_roc.png"
    plt.savefig(filename)
    plt.close()

def plot_pr_curve(y_test, y_prob, model_name):
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure()
    plt.plot(recall, precision, label=model_name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.legend()
    filename = f"results/{model_name.replace(' ', '_')}_pr.png"
    plt.savefig(filename)
    plt.close()


def tune_threshold(y_test, y_prob):
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_threshold = 0.5
    best_recall = 0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        r = recall_score(y_test, y_pred)
        if r > best_recall:
            best_recall = r
            best_threshold = t

    print("\nBest Threshold:", best_threshold)
    print("Recall at best threshold:", best_recall)
    return best_threshold

def save_results(results_list, output_path="results/metrics/metrics.csv"):
    df = pd.DataFrame(results_list)
    df.to_csv(output_path, index=False)
    print("\nResults saved to", output_path)