# Практическая работа №2. Классификация изображений методом Bag of Visual Words (OpenCV + PyTorch)

## Постановка задачи
Разработать консольное приложение на языке Python для классификации изображений архитектурных сооружений (28 классов, 2322 тестовых изображения) на основе подхода «мешок визуальных слов» (Bag of Visual Words, BoW). Приложение поддерживает извлечение локальных признаков классическими дескрипторами OpenCV и с **произвольного слоя** предобученных сверточных нейронных сетей PyTorch по его строковому имени через механизм forward hooks, а также три режима работы: обучение (`train`), тестирование (`test`) и классификацию одного изображения с визуализацией гистограммы (`predict`).

---

## Архитектура и схемы работы

### Схема выполнения от `main.py`
```text
main.py (cli_argument_parser -> main)
 ├── --list_layers ──► FeatureExtractor.create() ──► вывод всех доступных имён слоёв CNN
 ├── --mode train  ──► run_train()
 │                      ├── ArchitectureDataLoader.load("trainval")
 │                      ├── BagOfWords.fit()
 │                      └── BagOfWords.save_model(.pkl)
 ├── --mode test   ──► run_test()
 │                      ├── BagOfWords.load_model(.pkl)
 │                      ├── ArchitectureDataLoader.load("test")
 │                      ├── BagOfWords.predict_batch()
 │                      └── compute_and_show_metrics() (+ CSV / Confusion Matrix)
 └── --mode predict ─► run_predict()
                        ├── BagOfWords.load_model(.pkl)
                        ├── read_image() ──► BagOfWords.predict()
                        └── plot_histogram() / visualize_image_with_histogram()
```

### Схема алгоритма Bag of Visual Words (BoW)
```text
[Изображения]
      │
      ▼
FeatureExtractor (SIFT / ORB / AKAZE или CNN + forward hook)
      │  матрица локальных дескрипторов (N x D)
      ▼
PCA (сжатие размерности D -> 128 при D > 128)
      │
      ▼
MiniBatchKMeans (K кластеров) ──► Словарь визуальных слов (K центроидов)
      │
      ▼
Квантование дескрипторов ──► Гистограмма частот (длина K)
      │
      ▼
Степенная нормализация (sqrt) + L2-нормализация ──► TF-IDF (L2)
      │
      ▼
Классификатор (LogisticRegression / SVM / RandomForest)
      │
      ▼
[Предсказанный класс]
```

### Получение признаков с произвольного слоя и их преобразование
Для извлечения тензора с любого слоя сети по его строковому имени (аргумент `--layer`) в `CnnExtractorBase` используется словарь модулей `dict(model.named_modules())` и хук PyTorch `register_forward_hook`:

```text
Входное BGR-изображение
   ──► Препроцессинг: BGR->RGB, Resize(input_size x input_size), ToTensor [0..1],
                      Normalize(ImageNet mean/std), unsqueeze(0)
   ──► Прямой проход model(tensor)
   ──► Forward Hook на слое modules[layer_name] перехватывает тензор (1, C, H, W)
   ──► Постпроцессинг выхода:
         squeeze(0)           -> (C, H, W)
         permute(1, 2, 0)     -> (H, W, C)
         reshape(H * W, C)    -> матрица из H*W локальных дескрипторов длины C
         L2-нормализация строк -> готовые дескрипторы (N, C) для PCA и K-Means
```

---

## Использованные алгоритмы

### Классические дескрипторы (OpenCV)
- **SIFT** (`cv2.SIFT_create`): инвариантен к масштабу и повороту, размерность дескриптора — 128.
- **ORB** (`cv2.ORB_create`): быстрый бинарный дескриптор, размерность — 32.
- **AKAZE** (`cv2.AKAZE_create`): дескриптор в нелинейном масштабном пространстве, размерность — 61.

### Нейросетевые модели (PyTorch / torchvision)
Единый конвейер пре- и постпроцессинга реализован в базовом классе `CnnExtractorBase`:
- **Препроцессинг:** конвертация BGR → RGB, масштабирование до `input_size × input_size`, преобразование в тензор `[0, 1]`, поканальная нормализация со статистиками ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), добавление оси батча `(1, 3, H, W)`.
- **Постпроцессинг выхода:** перехват тензора `(1, C, H, W)` с целевого слоя через `register_forward_hook`, разворачивание пространственных ячеек карты признаков в набор локальных дескрипторов `(H*W, C)` и их построчная L2-нормализация. Для одномерных слоёв (например, `avgpool`) выход приводится к форме `(1, C)`.
- **Поддерживаемые модели:**
  - **EfficientNet-B0** (`input_size=320`, слой по умолчанию `features.8`, выход `(1, 1280, 10, 10)` → 100 дескрипторов размерности 1280).
  - **EfficientNet-V2-S** (`input_size=384`, слой по умолчанию `features.7`, выход `(1, 1280, 12, 12)` → 144 дескриптора размерности 1280).
  - **ResNet-18** (`input_size=224`, слой по умолчанию `layer4`, выход `(1, 512, 7, 7)` → 49 дескрипторов размерности 512).
  - **MobileNetV2** (`input_size=224`, слой по умолчанию `features.18`, выход `(1, 1280, 7, 7)` → 49 дескрипторов размерности 1280).

---

## Программная реализация
- `main.py` — парсер аргументов `cli_argument_parser`, пайплайны `run_train`, `run_test`, `run_predict`, вывод списка слоёв `--list_layers`, логирование (`logging`).
- `models/feature_extractors.py` — абстрактный класс `FeatureExtractor` с фабричным методом `create()`, базовые классы `ClassicalExtractor` и `CnnExtractorBase`, наследники `SIFTExtractor`, `ORBExtractor`, `AKAZEExtractor`, `EfficientNetB0Extractor`, `EfficientNetV2SExtractor`, `ResNet18Extractor`, `MobileNetV2Extractor`.
- `models/bow_model.py` — класс `BagOfWords` (`PCA`, `MiniBatchKMeans`, `TfidfTransformer`, `compute_histogram`, `fit`, `predict`, `predict_batch`, `save_model`, `load_model`).
- `utils/dataset_loader.py` — абстрактный интерфейс `DataLoader` и его наследник `ArchitectureDataLoader` для датасета архитектурных сооружений (`NNSUDataset` + `ExtDataset`).
- `utils/image_utils.py` — `read_image` (поддержка Unicode-путей), `plot_histogram`, `visualize_image_with_histogram`.
- `utils/metrics.py` — `compute_and_show_metrics` (accuracy, `classification_report`, сохранение матрицы рассогласования).

---

## Инструкция по сборке и установке

1. Создайте виртуальное окружение в корне проекта:
```bash
python -m venv .venv
```

2. Активируйте виртуальное окружение:
- Windows (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```
- Linux / macOS:
```bash
source .venv/bin/activate
```

3. Установите зависимости:
```bash
pip install opencv-python numpy scikit-learn torch torchvision matplotlib seaborn joblib
```

---

## Инструкция по запуску

### Просмотр всех доступных имён слоёв нейросети
```bash
python main.py --extractor efficientnet_b0 --list_layers
```

### 1. Обучение модели (`train`)
```bash
python main.py --mode train \
  --data_dir /path/to/dataset \
  --extractor efficientnet_b0 \
  --layer features.8 \
  --n_clusters 1500 \
  --classifier logreg \
  --model_path saved/effnet_b0_320_logreg_k1500.pkl
```

### 2. Тестирование модели (`test`)
```bash
python main.py --mode test \
  --data_dir /path/to/dataset \
  --model_path saved/effnet_b0_320_logreg_k1500.pkl \
  --cm_path saved/confusion_matrix.png \
  --results_csv saved/test_results.csv
```

### 3. Классификация одного изображения (`predict`)
```bash
python main.py --mode predict \
  --model_path saved/effnet_b0_320_logreg_k1500.pkl \
  --image_path /path/to/image.jpg \
  --hist_save saved/histogram.png \
  --vis_save saved/prediction_result.png
```

---

## Результаты экспериментов

Тестирование проводилось на полном тестовом наборе данных из **28 классов** (2322 изображения):

| Экстрактор | Слой (`--layer`) | Размер входа | Словарь (`K`) | Классификатор | Доп. обработка | Accuracy |
|------------|------------------|--------------|---------------|---------------|----------------|----------|
| EfficientNet-B0 | `features.8` | 224×224 | 150 | SVM (RBF) | StandardScaler | 68.82% |
| EfficientNet-V2-S | `features.7` | 384×384 | 500 | SVM (RBF) | PCA(128) + TF-IDF | 71.62% |
| EfficientNet-B0 | `features.8` | 224×224 | 800 | SVM (RBF) | TF-IDF | 74.68% |
| EfficientNet-B0 | `features.8` | 320×320 | 1000 | SVM (RBF) | PCA(128) + TF-IDF | 74.81% |
| EfficientNet-B0 | `features.8` | 224×224 | 1000 | LogisticRegression | PCA(128) + TF-IDF | 77.05% |
| **EfficientNet-B0** | **`features.8`** | **320×320** | **1500** | **LogisticRegression** | **PCA(128) + TF-IDF** | **81.78%** |

**Вывод:** наибольшее качество (**81.78%**, macro F1 = **0.8399**, weighted F1 = **0.8300**) достигнуто при использовании `EfficientNet-B0` (слой `features.8`, вход `320×320`), сжатия дескрипторов через `PCA(128)`, словаря из `1500` визуальных слов, взвешивания `TF-IDF` и линейного классификатора `LogisticRegression`.

## Примеры команд для запуска

### 1. Просмотр доступных слоёв нейросети
```powershell
python main.py --extractor efficientnet_b0 --list_layers
python main.py --extractor resnet18 --list_layers
python main.py --extractor mobilenet_v2 --list_layers
python main.py --extractor efficientnet_v2_s --list_layers
```

### 2. Тестирование и инференс лучшей модели (81.78%)
Тестирование на всём датасете (28 классов, 2322 изображения):
```powershell
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/effnet_b0_320_logreg_k1500.pkl --cm_path saved/cm_best.png --results_csv saved/res_best.csv
```

Классификация одного изображения (`data/kreml.jpg`) с визуализацией BoW-гистограммы:
```powershell
python main.py --mode predict --model_path saved/effnet_b0_320_logreg_k1500.pkl --image_path data/kreml.jpg --hist_save saved/hist.png --vis_save saved/vis.png --show
```

### 3. Быстрая демонстрация произвольного слоя по имени (`--layer`)
Ограничение `--max_per_class 20` позволяет обучить и проверить модель на любом слое за ~15–20 секунд:
```powershell
python main.py --mode train --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --extractor efficientnet_b0 --layer features.4 --n_clusters 100 --classifier logreg --max_per_class 20 --model_path saved/demo_layer.pkl
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/demo_layer.pkl --max_per_class 20
python main.py --mode predict --model_path saved/demo_layer.pkl --image_path data/kreml.jpg --vis_save saved/vis_demo.png --show
```

### 4. Классические дескрипторы OpenCV (SIFT, ORB, AKAZE)
```powershell
# SIFT
python main.py --mode train --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --extractor sift --n_clusters 100 --classifier svm --max_per_class 20 --model_path saved/demo_sift.pkl
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/demo_sift.pkl --max_per_class 20

# ORB
python main.py --mode train --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --extractor orb --n_clusters 100 --classifier svm --max_per_class 20 --model_path saved/demo_orb.pkl
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/demo_orb.pkl --max_per_class 20

# AKAZE
python main.py --mode train --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --extractor akaze --n_clusters 100 --classifier svm --max_per_class 20 --model_path saved/demo_akaze.pkl
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/demo_akaze.pkl --max_per_class 20
```

### 5. Другие нейросети и классификаторы
```powershell
# ResNet-18 (слой layer3, Random Forest)
python main.py --mode train --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --extractor resnet18 --layer layer3 --n_clusters 100 --classifier rf --max_per_class 20 --model_path saved/demo_resnet.pkl
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/demo_resnet.pkl --max_per_class 20

# MobileNetV2 (слой features.14, SVM)
python main.py --mode train --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --extractor mobilenet_v2 --layer features.14 --n_clusters 100 --classifier svm --max_per_class 20 --model_path saved/demo_mobilenet.pkl
python main.py --mode test --data_dir "C:\Users\egoro\Downloads\Dataset\Dataset" --model_path saved/demo_mobilenet.pkl --max_per_class 20
```

### 6. Справка по всем аргументам CLI
```powershell
python main.py --help
```

