# Практическая работа №2. Классификация изображений с использованием библиотеки OpenCV

## Постановка задачи

Разработать консольное приложение на языке Python для классификации изображений архитектурных сооружений городов РФ (28 классов из выборок `NNSUDataset` и `ExtDataset`) на основе подхода **«мешок визуальных слов» (Bag of Visual Words, BoW)**.

Приложение поддерживает извлечение признаков двумя способами:

1. **Классические локальные дескрипторы (OpenCV):** `SIFT`, `ORB`, `AKAZE`.
2. **Признаки со свёрточных слоёв предобученных нейронных сетей (PyTorch):** `ResNet-18`, `MobileNetV2`.

Поверх полученных BoW-гистограмм обучается выбранный классификатор машинного обучения (`SVM`, `RandomForest` или `LogisticRegression`).

## Использованные алгоритмы

### 1. Подход Bag of Visual Words (BoW)

1. **Извлечение локальных дескрипторов:** для каждого изображения формируется матрица признаков размера $(N, D)$, где $N$ — число локальных признаков, $D$ — размерность дескриптора.
2. **Построение словаря визуальных слов:** объединённый набор дескрипторов тренировочной выборки кластеризуется методом `MiniBatchKMeans` на $K$ кластеров (`n_clusters`). Центры кластеров образуют словарь визуальных слов.
3. **Построение BoW-гистограммы:** каждый дескриптор изображения сопоставляется ближайшему визуальному слову, подсчитывается частота встречаемости каждого слова, после чего вектор гистограммы нормируется по $L_2$-норме.
4. **Классификация:** нормализованные гистограммы стандартизируются (`StandardScaler`) и подаются на вход классификатору (`SVC` с RBF-ядром, `RandomForestClassifier` или `LogisticRegression`).

### 2. Классические методы извлечения признаков (OpenCV)

Изображение предварительно переводится в оттенки серого (`cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`):

* **SIFT** (`cv2.SIFT_create`) — инвариантные к масштабу и повороту дескрипторы размерности $D = 128$.
* **ORB** (`cv2.ORB_create`) — быстрые бинарные дескрипторы размерности $D = 32$.
* **AKAZE** (`cv2.AKAZE_create`) — нелинейное масштабное пространство, размерность $D = 61$.

### 3. Нейросетевые экстракторы признаков (PyTorch)

Для обеих нейросетей используются предобученные на ImageNet веса и единый конвейер предобработки и обработки выхода:

* **Предварительная обработка (Preprocessing):**
  1. Конвертация цветового пространства из `BGR` (OpenCV) в `RGB`.
  2. Изменение размера изображения до $224 \times 224$ пикселей (`Resize((224, 224))`).
  3. Преобразование в тензор формата $(C, H, W)$ с масштабированием значений пикселей в диапазон $[0, 1]$ (`ToTensor()`).
  4. Поканальная нормализация по статистикам ImageNet: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$.

* **Обработка выхода сети (Postprocessing):**
  С помощью `forward_hook` перехватывается выходной тензор заданного свёрточного слоя формы $(1, C, H, W)$:
  * для **ResNet-18** — последний свёрточный блок `model.layer4` (форма $(1, 512, 7, 7)$);
  * для **MobileNetV2** — последний блок `model.features[-1]` (форма $(1, 1280, 7, 7)$).

  Затем размерность батча удаляется, оси переставляются в $(H, W, C)$, и карта признаков разворачивается в матрицу локальных дескрипторов формы $(H \cdot W, C)$ типа `float32` (49 локальных дескрипторов размерности 512 или 1280 на изображение), которая передаётся в `BagOfWords`.

## Описание программной реализации

### Структура проекта

```text
2_ImageClassification/
├── main.py                       # Точка входа, CLI-парсер и пайплайны train/test/predict
├── models/
│   ├── __init__.py
│   ├── feature_extractors.py     # Иерархия экстракторов признаков (OpenCV + PyTorch)
│   └── bow_model.py              # Класс BagOfWords
└── utils/
    ├── __init__.py
    ├── image_utils.py            # Чтение изображений и визуализация гистограмм
    ├── dataset_loader.py         # Интерфейс DataLoader и ArchitectureDataLoader
    └── metrics.py                # Расчёт метрик и построение матрицы рассогласования
```

### `utils/image_utils.py`

* `read_image(image_path: str) -> np.ndarray` — чтение BGR-изображения с поддержкой Unicode-путей (`np.fromfile` + `cv2.imdecode`) и проверкой ошибок.
* `plot_histogram(histogram, title, save_path, show)` — отрисовка нормализованной BoW-гистограммы с сохранением в файл.
* `visualize_image_with_histogram(image, histogram, predicted_class, save_path, show)` — совместная визуализация исходного изображения (с подписью предсказанного класса) и его BoW-гистограммы.

### `utils/dataset_loader.py`

* `DataLoader` — абстрактный базовый класс с методом `load(split)`.
* `ArchitectureDataLoader(DataLoader)` — загружает изображения из директорий `trainval` или `test` (объединяя `NNSUDataset` и `ExtDataset`), формирует отсортированный список классов и целочисленные метки. Поддерживает исключение папки `00_Other` и ограничение числа изображений на класс (`max_per_class`).

### `utils/metrics.py`

* `compute_and_show_metrics(y_true, y_pred, class_names, save_path) -> float` — вычисляет общую точность (`accuracy`), выводит `classification_report` (precision, recall, f1-score) в лог и при указании `save_path` сохраняет тепловую карту матрицы рассогласования (`confusion_matrix`).

### `models/feature_extractors.py`

* `FeatureExtractor` — абстрактный класс с методом `detect_and_compute(image)` и статическим фабричным методом `FeatureExtractor.create(method, **kwargs)`.
* `ClassicalExtractor(FeatureExtractor)` — базовый класс для дескрипторов OpenCV и его наследники: `SIFTExtractor`, `ORBExtractor`, `AKAZEExtractor`.
* `CnnExtractorBase(FeatureExtractor)` — базовый класс для извлечения признаков с заданного слоя PyTorch-модели и его наследники: `ResNet18Extractor`, `MobileNetV2Extractor`.

### `models/bow_model.py`

* `BagOfWords` — реализует полный цикл BoW:
  * `fit(image_paths, labels, class_names)` — извлечение дескрипторов, обучение `MiniBatchKMeans`, построение гистограмм и обучение ML-классификатора;
  * `compute_histogram(image)` — вычисление $L_2$-нормализованной гистограммы для одного изображения;
  * `predict(image)` / `predict_batch(image_paths)` — предсказание класса;
  * `save_model(path)` / `load_model(path)` — сериализация и загрузка обученной модели через `joblib`.

### `main.py`

* `cli_argument_parser()` — разбор аргументов командной строки.
* `run_train(args)` — пайплайн обучения модели на выборке `trainval` и сохранения в `.pkl`.
* `run_test(args)` — пайплайн оценки модели на выборке `test` с расчётом метрик и опциональным сохранением предсказаний в `.csv` и матрицы ошибок в `.png`.
* `run_predict(args)` — классификация одного изображения с сохранением/отображением BoW-гистограммы.
* `main()` — интеграция всех компонентов с логированием (`logging`) и обработкой исключений.

## Инструкция по запуску

### Установка зависимостей

```bash
pip install opencv-python numpy scikit-learn torch torchvision matplotlib seaborn joblib
```

### 1. Режим обучения (`train`)

```powershell
python main.py --mode train ^
  --data_dir "C:\path\to\Dataset" ^
  --extractor mobilenet_v2 ^
  --n_clusters 50 ^
  --classifier svm ^
  --max_per_class 20 ^
  --model_path saved/test_mobilenet_v2.pkl
```

*Доступные значения `--extractor`: `sift`, `orb`, `akaze`, `resnet18`, `mobilenet_v2`.*  
*Доступные значения `--classifier`: `svm`, `rf`, `logreg`.*

### 2. Режим тестирования (`test`)

```powershell
python main.py --mode test ^
  --data_dir "C:\path\to\Dataset" ^
  --model_path saved/test_mobilenet_v2.pkl ^
  --max_per_class 20 ^
  --cm_path results/cm_mobilenet_v2.png ^
  --results_csv results/preds_mobilenet_v2.csv
```

### 3. Режим классификации одного изображения (`predict`)

```powershell
python main.py --mode predict ^
  --model_path saved/test_mobilenet_v2.pkl ^
  --image_path "C:\path\to\Dataset\test\NNSUDataset\01_NizhnyNovgorodKremlin\image.jpg" ^
  --hist_save results/hist.png ^
  --vis_save results/pred_vis.png
```

## Результаты экспериментов

Тестирование проводилось в одинаковых условиях на 28 классах архитектурных сооружений (выборка `trainval` — до 20 изображений на класс, 553 изображения; выборка `test` — до 20 изображений на класс, 550 изображений; размер словаря $K = 50$, классификатор `SVM` с RBF-ядром).

### 1. BoW + ORB
* **Accuracy:** `0.1582` (`15.82%`)
* **Macro F1:** `0.1510` | **Weighted F1:** `0.1518`
* Матрица рассогласования: `results/cm_orb.png`

### 2. BoW + SIFT
* **Accuracy:** `0.2382` (`23.82%`)
* **Macro F1:** `0.2275` | **Weighted F1:** `0.2282`
* Матрица рассогласования: `results/cm_test.png`

### 3. BoW + ResNet-18 (`layer4`)
* **Accuracy:** `0.4236` (`42.36%`)
* **Macro F1:** `0.4041` | **Weighted F1:** `0.4025`
* Матрица рассогласования: `results/cm_resnet18.png`

### 4. BoW + MobileNetV2 (`features[-1]`)
* **Accuracy:** `0.4582` (`45.82%`)
* **Macro F1:** `0.4377` | **Weighted F1:** `0.4358`
* Матрица рассогласования: `results/cm_mobilenet_v2.png`

### Сводная таблица результатов

| Метод извлечения признаков | Тип | Параметры | Классификатор | Accuracy | Macro F1 | Weighted F1 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **ORB** | Классический (OpenCV) | `n_clusters=50`, `max_per_class=20` | SVM (RBF) | 0.1582 (15.82%) | 0.1510 | 0.1518 |
| **SIFT** | Классический (OpenCV) | `n_clusters=50`, `max_per_class=20` | SVM (RBF) | 0.2382 (23.82%) | 0.2275 | 0.2282 |
| **ResNet-18 (`layer4`)** | CNN (PyTorch) | `n_clusters=50`, `max_per_class=20` | SVM (RBF) | 0.4236 (42.36%) | 0.4041 | 0.4025 |
| **MobileNetV2 (`features[-1]`)** | CNN (PyTorch) | `n_clusters=50`, `max_per_class=20` | SVM (RBF) | **0.4582 (45.82%)** | **0.4377** | **0.4358** |

## Выводы

1. Реализовано модульное приложение для классификации изображений на основе подхода Bag of Visual Words с единым интерфейсом `FeatureExtractor`, объединяющим классические дескрипторы OpenCV и глубокие признаки свёрточных нейронных сетей PyTorch.
2. Все протестированные модели существенно превосходят уровень случайного угадывания для 28 классов ($1/28 \approx 3.57\%$).
3. Среди классических методов `SIFT` (`23.82%`) ожидаемо превзошёл `ORB` (`15.82%`) за счёт более информативных вещественных дескрипторов размерности 128 и лучшей устойчивости к изменению масштаба и ракурса съёмки.
4. Использование признаков со свёрточных слоёв предобученных CNN в рамках BoW обеспечило почти двукратный прирост качества по сравнению с `SIFT`: `ResNet-18` показал точность `42.36%`, а наилучший результат продемонстрировала модель `MobileNetV2` — `45.82%` (Macro F1 = `0.4377`). Это объясняется тем, что глубокие слои CNN извлекают высокоуровневые семантические признаки архитектурных элементов (купола, колонны, фасады), тогда как локальные дескрипторы OpenCV описывают лишь низкоуровневые градиенты и углы.