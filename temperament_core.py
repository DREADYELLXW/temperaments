"""Классификация темперамента по аудио (логика из ИиТ.ipynb)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import librosa
import numpy as np
from tensorflow.keras.models import load_model

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = APP_DIR / "temperament_model.h5"
DEFAULT_SCALER_PATH = APP_DIR / "scaler.pkl"

LABELS_RU = {
    0: "Сангвиник",
    1: "Флегматик",
    2: "Холерик",
    3: "Меланхолик",
}

DESCRIPTIONS_RU = {
    0: "Живой, оптимистичный, энергичный характер.",
    1: "Спокойный, уравновешенный, неторопливый характер.",
    2: "Энергичный, импульсивный, целеустремлённый характер.",
    3: "Чувствительный, задумчивый, склонный к рефлексии характер.",
}

COLORS = {
    0: "#e74c3c",
    1: "#3498db",
    2: "#f39c12",
    3: "#9b59b6",
}


def extract_mfcc(y: np.ndarray, sr: int) -> np.ndarray:
    return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)


class TemperamentClassifier:
    def __init__(
        self,
        model_path: str | Path | None = None,
        scaler_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.scaler_path = Path(scaler_path or DEFAULT_SCALER_PATH)
        self.model = None
        self.scaler = None

    @property
    def is_ready(self) -> bool:
        return self.model_path.is_file() and self.scaler_path.is_file()

    def load(self) -> None:
        if not self.is_ready:
            raise FileNotFoundError(
                "Не найдены файлы модели.\n"
                f"  {self.model_path}\n"
                f"  {self.scaler_path}\n\n"
                "Скачайте temperament_model.h5 и scaler.pkl из Colab "
                "и положите в папку с программой."
            )
        self.model = load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def predict(self, file_path: str | Path) -> dict:
        if self.model is None or self.scaler is None:
            self.load()

        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Файл не найден: {path}")

        y, sr = librosa.load(str(path), sr=None)
        features = extract_mfcc(y, sr)
        if features is None or features.size == 0:
            raise ValueError("Не удалось извлечь признаки из аудио")

        features_scaled = self.scaler.transform([features])[..., np.newaxis]
        probs = self.model.predict(features_scaled, verbose=0)[0]
        predicted = int(np.argmax(probs))

        return {
            "class_id": predicted,
            "label": LABELS_RU[predicted],
            "description": DESCRIPTIONS_RU[predicted],
            "confidence": float(probs[predicted]),
            "probabilities": {LABELS_RU[i]: float(probs[i]) for i in range(4)},
            "file_name": path.name,
        }
