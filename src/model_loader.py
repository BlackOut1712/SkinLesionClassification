import json
from pathlib import Path

import tensorflow as tf

from src.gradcam import build_gradcam
from src.config import (
    MODEL_PATH,
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    NUM_CHANNELS,
    NUM_CLASSES
)

def load_model(model_path: Path=MODEL_PATH) -> tf.keras.Model:
    """
    Ładuje model ze ścieżki podanej w config.py
    """
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError("[Model loading failed!] Model cannot be loaded.") from error

def load_gradcam(model: tf.keras.Model):
    """
    Buduje gradcam na podstawie przekazanego modelu
    """
    gradcam = build_gradcam(model)
    return gradcam

def load_class_names(class_names_path: Path=CLASS_NAMES_PATH) -> list[str]:
    """
    Wczytuje listę etykiet ze ścieżki podanej w config.py
    """
    try:
        with open(class_names_path, encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise ValueError("[Class names loading failed!] Class names cannot be loaded.") from error 

def validate_model(model: tf.keras.Model,
                   class_names: list[str]) -> None:
    """
    Przeprowadza walidację modelu i wczytanych etykiet.
    Sprawdza rozmiar jakiego model oczekuje na wejściu, co zwraca na wyjściu,
    czy lista etykiet nie ma duplikatów oraz czy liczba klas 
    zgadza się z liczbą wartości wyjściowych modelu. 
    """
    expected_input_shape = (*IMAGE_SIZE, NUM_CHANNELS)

    if tuple(model.input_shape[1:]) != expected_input_shape:
        raise ValueError("[Model validation failed!] Unexpected model input shape.")

    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            "[Model validation failed!] Unexpected number of model outputs."
        )

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            "[Model validation failed!] Incorrect number of class names."
        )

    if len(set(class_names)) != len(class_names):
        raise ValueError(
            "[Model validation failed!] Duplicate class names."
        )
