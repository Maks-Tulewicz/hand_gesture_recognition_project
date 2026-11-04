# Pierwszy trening (Keras, Colab, 2026-11-03)

- **Kod:** `notebooks/legacy/colab_tf_baseline.py`
- **Model:** `model_gestures.keras` (poza Gitem)
- **Dane:** głębia 128×128, klasy a, b, l, v, f, y, surowe milimetry bez skalowania
- **Podział:** trening A, B, C (9744), walidacja D (3289), test E (3174)
- **Trening:** 15 epok, batch 32, Adam, zapisana ostatnia epoka

| Zbiór | Accuracy | Loss |
|---|---|---|
| Trening (epoka 15) | 0,9999 | 0,0005 |
| Walidacja, osoba D (epoka 15) | 0,9605 | 1,3933 |
| Test, osoba E | 0,8642 | 9,1895 |

Wyniki przepisane ze zrzutu ekranu. Brak historii w pliku, macierzy pomyłek i ustalonego ziarna losowego.
