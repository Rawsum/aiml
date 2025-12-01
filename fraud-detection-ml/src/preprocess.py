import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from src.config import RANDOM_STATE, TEST_SIZE, SMOTE_K

def load_data(path):
    df = pd.read_csv(path)
    return df

def feature_target_split(df, target_col="Class"):
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    return X, y

def scale_time_amount(X_train, X_test):
    scaler = RobustScaler()
    for col in ["Amount", "Time"]:
        if col in X_train.columns:
            X_train[[col]] = scaler.fit_transform(X_train[[col]])
            X_test[[col]] = scaler.transform(X_test[[col]])
    return X_train, X_test

def train_test_smote(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, k_neighbors=SMOTE_K):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train_scaled, X_test_scaled = scale_time_amount(X_train.copy(), X_test.copy())
    smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    return X_train_res, X_test_scaled, y_train_res, y_test
