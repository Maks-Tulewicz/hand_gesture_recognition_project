# Rozpoznawanie gestów dłoni (Kinect v1)

Kod piszesz lokalnie w VS Code, a ta sama komenda uruchamia trening na laptopie i w Colabie.

## Pierwsze uruchomienie lokalnie

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
pytest
```

W VS Code wybierz interpreter `.venv` (`Ctrl+Shift+P` → *Python: Select Interpreter*). Nowe terminale aktywują go wtedy same.

## Trening lokalny

```bash
source .venv/bin/activate

# szybka próba: 500 próbek, 2 epoki
python -m hand_gestures.train --config config/baseline_depth.yaml --limit 500 --epochs 2

# pełny trening
python -m hand_gestures.train --config config/baseline_depth.yaml
```

Pełny trening na tym laptopie to szacunkowo 25–30 minut (CPU). W Colabie z GPU epoka zajmowała ok. 6 s, więc lokalnie uruchamiaj raczej próby, a dłuższe treningi w Colabie.

Każde uruchomienie tworzy folder `experiments/<data>_<nazwa>/`:

| Plik | Zawartość |
|---|---|
| `config.yaml` | Użyte ustawienia |
| `history.csv`, `curves.png` | Przebieg treningu |
| `metrics.json` | Wynik najlepszej epoki i macierz pomyłek |
| `best_model.pt` | Wagi, klasy i skala wejścia (poza Gitem) |

Zbiór testowy nie jest liczony domyślnie. Flagę `--test` dodaj dopiero dla ostatecznie wybranego modelu, żeby decyzje podejmować tylko na walidacji.

## Trening w Colabie

Jednorazowo:

1. Załóż prywatne repozytorium na GitHubie i wyślij kod:
   ```bash
   git add .
   git commit -m "Set up training environment"
   git remote add origin https://github.com/TWOJ_LOGIN/hand-gesture-recognition.git
   git push -u origin master
   ```
2. Wgraj `data/shards.zip` na Dysk Google do `MyDrive/hand-gesture-recognition/`.
3. Utwórz token GitHub (fine-grained, dostęp tylko do tego repozytorium, *Contents: read*) i dodaj go w Colabie w *Secrets* jako `GITHUB_TOKEN`.

Za każdym razem:

1. Lokalnie: `git add .`, `git commit -m "opis"`, `git push`.
2. Otwórz `notebooks/colab_train.ipynb` w Colabie (*Plik → Otwórz notatnik → GitHub*), wybierz GPU i kliknij *Uruchom wszystko*.
3. Wyniki znajdziesz na Dysku Google w `hand-gesture-recognition/experiments/`.

Ustawienia eksperymentu zmieniaj w `config/`, a nie w notatniku.

## Struktura

```text
config/         ustawienia eksperymentów (YAML)
data/           dane, poza Gitem
experiments/    wyniki treningów
notebooks/      colab_train.ipynb oraz stary skrypt w legacy/
scripts/        przygotowanie danych i setup_env.sh
src/hand_gestures/
    data.py     wczytywanie danych
    models.py   definicje sieci
    train.py    trening i ocena
tests/          szybkie testy na danych syntetycznych
```

Dane odtwarzają: `scripts/split_dataset.py`, a potem `scripts/shard_creation_script.py`.

## Narzędzia

| Narzędzie | Do czego | Dlaczego |
|---|---|---|
| `venv` + `pip` | Osobne środowisko projektu | Wbudowane w Pythona, nic dodatkowego nie trzeba instalować |
| `pyproject.toml` | Lista potrzebnych bibliotek | Pozwala Colabowi zainstalować projekt jedną komendą |
| `requirements.lock.txt` | Dokładne wersje lokalne | Środowisko można odtworzyć po awarii lub na innym komputerze |
| PyTorch | Sieci neuronowe | Działa w Colabie, ma gotowe modele do transfer learningu i prosty eksport do ONNX, zgodnie z planem projektu |
| NumPy, OpenCV | Dane i obrazy | Używane przez skrypty przygotowania danych |
| scikit-learn | Metryki, później SVM | Standard w klasycznym ML |
| Matplotlib | Wykresy | Pozwalają zobaczyć przeuczenie |
| PyYAML | Pliki konfiguracyjne | Czytelne ustawienia poza kodem |
| pytest, ruff | Testy i kontrola stylu | Szybko wykrywają błędy przed wysłaniem kodu do Colaba |
| Git, GitHub | Historia i przenoszenie kodu | Colab pobiera dokładnie tę wersję, którą wysłałeś |
| Colab, Dysk Google | GPU i przechowywanie | Laptop ma tylko Intel Iris Xe, a PyTorch z GPU wymaga tu NVIDIA. Dysk zachowuje dane i wyniki po rozłączeniu sesji |

Na razie usunięte, bo nic z nich nie korzysta: TensorFlow, wandb, TensorBoard, pandas, seaborn, Jupyter (w VS Code wystarcza `ipykernel`), albumentations, MediaPipe, ONNX. Można je dodać, gdy będą potrzebne.

## Nowa biblioteka

1. Dopisz ją do `dependencies` w `pyproject.toml`.
2. Uruchom:
   ```bash
   pip install -e .
   pip freeze --exclude-editable > /tmp/lock.txt
   ```
3. Zastąp pakiety w `requirements.lock.txt` zawartością `/tmp/lock.txt`, a 3 pierwsze wiersze nagłówka zostaw bez zmian.

Aktywne `.venv` jest tu ważne, bo inaczej do listy trafią pakiety ROS.

## ROS a ten projekt

`~/.bashrc` wczytuje ROS 2, który ustawia `PYTHONPATH` w każdym terminalu. Aktywacja `.venv` czyści tę zmienną. Żeby użyć ROS-a w tym samym terminalu po `deactivate`, otwórz nowy terminal.
