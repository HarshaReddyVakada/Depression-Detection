"""Training script (example). This script demonstrates how to:
- load a raw EEG file
- preprocess -> epoch -> extract features
- train a scikit-learn SVM classifier
Note: adapt paths and dataset specifics to your data.
"""
import argparse
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from src.preprocess import load_raw_eeg, bandpass_filter
from src.features import epoch_and_extract
from src.models import build_sklearn_svm

def features_to_matrix(features_list):
    df = pd.DataFrame(features_list)
    df = df.fillna(0)
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=False, help='Path to example raw EEG file (EDF/FIF)')
    parser.add_argument('--label', type=int, default=0, help='Label for this file (0=healthy,1=depressed)')
    args = parser.parse_args()

    # Example single-file flow; for real dataset, loop over files and labels
    if not args.input:
        print('No input file provided. Exiting.')
        return

    raw = load_raw_eeg(args.input)
    raw = bandpass_filter(raw)
    feats = epoch_and_extract(raw)
    X = features_to_matrix(feats).values
    y = np.array([args.label]*len(X))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = build_sklearn_svm()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    os.makedirs('export', exist_ok=True)
    joblib.dump(model, 'export/svm_model.joblib')
    print('Model saved to export/svm_model.joblib')

if __name__ == '__main__':
    main()
