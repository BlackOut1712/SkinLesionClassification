# System wspomagania klasyfikacji zmian skórnych

## Opis projektu

Projekt został opracowany w ramach pracy inżynierskiej,
której celem było stworzenie systemu wspomagającego
diagnostykę zmian skórnych na podstawie obrazów
dermatoskopowych z wykorzystaniem metod uczenia głębokiego.

System wykorzystuje model konwolucyjnej sieci neuronowej
EfficientNet-B0, dostosowany do zadania wieloklasowej
klasyfikacji zmian skórnych na podstawie zbioru HAM10000.

System zaimplementowano w postaci webowej z użyciem
frameworka Streamlit.

## Model klasyfikacyjny

Model opracowano z wykorzystaniem architektury
EfficientNet-B0 oraz techniki transfer learning.

Do trenowania i ewaluacji modelu wykorzystano zbiór
obrazów dermatoskopowych HAM10000.

### Wyniki ewaluacji

| Metryka | Wartość |
| --- | ---: |
| Accuracy | 0,7821 |
| F1-macro | 0,6564 |
| Top-3 Accuracy | 0,9760 |

Ewaluację przeprowadzono na wydzielonym zbiorze testowym
pochodzącym ze zbioru HAM10000.

### Praca nad modelem

Etapy pracy nad dostrojeniem i adaptacją modelu do zadania klasyfikacji 
wieloklasowej zmian skórnych znajdują w katalogu /notebooks. Katalog ten
nie jest wymagany do uruchomienia aplikacji.

## Technologie

- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Pillow
- OpenCV
- tf-keras-vis
- streamlit-cropper

Pełna lista zależności wraz z wersjami znajduje się
w pliku `requirements.txt`.

## Wymagania systemowe

- Python 3.11.15
- Menedżer pakietów pip
- Przeglądarka internetowa

## Instalacja

Aplikacja została opracowana i przetestowana z wykorzystaniem
interpretera Python w wersji 3.11.15.

Przed przystąpieniem do instalacji należy sprawdzić wersję interpretera:

```bash
python --version
```

Oczekiwany wynik:

```text
Python 3.11.15
```

### 1. Pobranie projektu

    git clone https://github.com/BlackOut1712/SkinLesionClassification
    cd SkinLesionClassification

### 2. Utworzenie środowiska wirtualnego

    python -m venv .venv

### 3. Aktywacja środowiska wirtualnego

Windows (PowerShell):

    .\.venv\Scripts\Activate.ps1

Linux / macOS:

    source .venv/bin/activate

### 4. Instalacja zależności

    python -m pip install -r requirements.txt

## Uruchomienie aplikacji

W katalogu głównym projektu należy wykonać polecenie:

    python -m streamlit run app/main.py

Po uruchomieniu aplikacja będzie dostępna pod adresem:

    http://localhost:8501

## Instrukcja użytkowania

1. Wczytaj obraz dermatoskopowy.
2. Opcjonalnie wyznacz obszar zainteresowania (ROI).
3. Rozpocznij analizę obrazu.
4. Zapoznaj się z wynikami klasyfikacji.
5. Wybierz klasę docelową i parametry wizualizacji Grad-CAM.
6. Przeanalizuj wygenerowaną mapę istotności oraz
   ewentualne ostrzeżenia.

Projekt zrealizowany w ramach pracy inżynierskiej.
