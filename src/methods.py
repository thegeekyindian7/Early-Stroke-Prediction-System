from imblearn.over_sampling import SMOTE
from collections import Counter


def apply_smote(X_train, y_train, random_state=42):
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print("Before SMOTE:", Counter(y_train))
    print("After SMOTE:", Counter(y_resampled))
    return X_resampled, y_resampled


def get_class_weights(y_train):
    total = len(y_train)
    count_negative = (y_train == 0).sum()
    count_positive = (y_train == 1).sum()
    weight_for_0 = total / (2 * count_negative)
    weight_for_1 = total / (2 * count_positive)
    class_weights = {
        0: weight_for_0,
        1: weight_for_1
    }
    return class_weights