"""Model definitions:
- build_sklearn_svm: example to train an SVM on extracted features
- build_cnn_model: simple 1D-CNN for raw/eeg epochs (requires TF)
- build_lstm_model: sequence model for temporal dynamics
"""
import numpy as np
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras import layers, models

def build_sklearn_svm():
    model = SVC(kernel='rbf', probability=True, random_state=42)
    return model

def build_cnn_model(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(32, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, activation='relu'),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_lstm_model(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=False),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
