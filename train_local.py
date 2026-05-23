"""
Local training: creates temperament_model.h5 and scaler.pkl

Dataset folder structure:
    temperament_music/
        sanguine/   (*.mp3, *.wav)
        phlegmatic/
        choleric/
        melancholic/

Run: python train_local.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, MaxPooling1D
from tensorflow.keras.models import Sequential

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "temperament_music"
MODEL_PATH = APP_DIR / "temperament_model.h5"
SCALER_PATH = APP_DIR / "scaler.pkl"

LABELS_MAP = {"sanguine": 0, "phlegmatic": 1, "choleric": 2, "melancholic": 3}


def extract_mfcc(y, sr):
    return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)


def split_audio(y):
    total_len = len(y)
    train_end = int(0.75 * total_len)
    test_start = int(0.80 * total_len)
    return y[:train_end], y[test_start:]


def load_dataset(base_path: Path):
    audio_files, labels = [], []
    for temperament, label in LABELS_MAP.items():
        folder = base_path / temperament
        if not folder.is_dir():
            print(f"[SKIP] folder missing: {folder}")
            continue
        for name in os.listdir(folder):
            if name.lower().endswith((".mp3", ".wav")):
                audio_files.append(folder / name)
                labels.append(label)
    return audio_files, labels


def create_dataset(audio_files, labels):
    X_train, y_train, X_test, y_test = [], [], [], []
    total = len(audio_files)
    for i, (path, label) in enumerate(zip(audio_files, labels), 1):
        print(f"  [{i}/{total}] {path.name}", end="\r")
        try:
            y, sr = librosa.load(str(path), sr=None)
            y_tr, y_ts = split_audio(y)
            X_train.append(extract_mfcc(y_tr, sr))
            y_train.append(label)
            X_test.append(extract_mfcc(y_ts, sr))
            y_test.append(label)
        except Exception as exc:
            print(f"\n  [WARN] skip {path.name}: {exc}")
    print()
    return np.array(X_train), np.array(y_train), np.array(X_test), np.array(y_test)


def train_model(X_train, y_train, X_test, y_test, epochs=30):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)[..., np.newaxis]
    X_test_scaled = scaler.transform(X_test)[..., np.newaxis]

    model = Sequential(
        [
            Conv1D(
                64,
                kernel_size=3,
                padding="same",
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
                input_shape=(X_train_scaled.shape[1], 1),
            ),
            Conv1D(
                64,
                kernel_size=3,
                padding="same",
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
            ),
            MaxPooling1D(pool_size=2),
            Conv1D(
                128,
                kernel_size=3,
                padding="same",
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
            ),
            MaxPooling1D(pool_size=2),
            Flatten(),
            Dropout(0.2),
            Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
            Dropout(0.2),
            Dense(4, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    print("Training (may take 10-30+ min on CPU)...")
    model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=epochs,
        batch_size=8,
        callbacks=[early_stop],
        verbose=1,
    )
    return model, scaler


def main() -> int:
    print("=" * 50)
    print("  Train temperament model (local)")
    print("=" * 50)
    print(f"Data folder: {DATA_DIR}\n")

    if not DATA_DIR.is_dir():
        print("[ERROR] Dataset folder not found.")
        print("Create and fill:")
        print("  temperament_music/sanguine/")
        print("  temperament_music/phlegmatic/")
        print("  temperament_music/choleric/")
        print("  temperament_music/melancholic/")
        print("\nOr copy dataset from Google Drive (temperament_music).")
        return 1

    audio_files, labels = load_dataset(DATA_DIR)
    if len(audio_files) < 10:
        print(f"[ERROR] Too few audio files: {len(audio_files)}")
        print("Need mp3/wav in temperament subfolders.")
        return 1

    print(f"Found tracks: {len(audio_files)}")
    print("Extracting features...")
    X_train, y_train, X_test, y_test = create_dataset(audio_files, labels)
    if len(X_train) == 0:
        print("[ERROR] Could not read any audio files.")
        return 1

    model, scaler = train_model(X_train, y_train, X_test, y_test)
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nDone!")
    print(f"  {MODEL_PATH}")
    print(f"  {SCALER_PATH}")
    print("Now run: run.bat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
