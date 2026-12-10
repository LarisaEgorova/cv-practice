import os
import logging
from typing import List, Optional, Tuple

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from models.feature_extractors import FeatureExtractor
from utils.image_utils import read_image

logger = logging.getLogger(__name__)


class BagOfWords:
    def __init__(
        self,
        extractor_name: str = "sift",
        n_clusters: int = 100,
        classifier_name: str = "svm",
        max_descriptors: int = 200_000,
        weights_path: Optional[str] = None,
    ):
        if n_clusters < 1:
            raise ValueError("n_clusters должно быть положительным.")
        if max_descriptors < n_clusters:
            raise ValueError("max_descriptors должно быть не меньше n_clusters.")

        self.extractor_name = extractor_name.lower()
        self.n_clusters = n_clusters
        self.classifier_name = classifier_name
        self.max_descriptors = max_descriptors

        extractor_kwargs = {}
        if weights_path is not None:
            extractor_kwargs["weights_path"] = weights_path

        self.extractor = FeatureExtractor.create(
            self.extractor_name, **extractor_kwargs
        )
        self.weights_path = getattr(
            self.extractor, "weights_path", weights_path
        )
        self.feature_signature = getattr(
            self.extractor, "feature_signature", None
        )

        self.kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=42,
            batch_size=2048,
            n_init=10,
        )

        self.classifier = self._build_classifier(classifier_name)
        self.class_names: List[str] = []
        self.is_fitted = False

    @staticmethod
    def _build_classifier(name: str) -> Pipeline:
        name = name.lower()

        if name == "svm":
            clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
        elif name == "rf":
            clf = RandomForestClassifier(
                n_estimators=200, random_state=42, n_jobs=-1
            )
        elif name == "logreg":
            clf = LogisticRegression(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"Неизвестный классификатор: {name}")

        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])

    def _extract_descriptors(self, path: str) -> np.ndarray:
        image = read_image(path)
        descriptors = self.extractor.detect_and_compute(image)

        if (
            descriptors.ndim != 2
            or descriptors.shape[1] != self.extractor.descriptor_dim
        ):
            raise ValueError(f"Неверная размерность дескрипторов: {path}")

        return descriptors

    def _sample_descriptors(self, image_paths: List[str]) -> np.ndarray:
        # Ограничиваем объём выборки для K-means примерно 64 МиБ.
        # Если K требует больше памяти, сохраняем минимум K строк.
        dim = self.extractor.descriptor_dim
        memory_limit = (64 * 1024 * 1024) // (4 * dim)
        limit = min(
            self.max_descriptors,
            max(self.n_clusters, memory_limit),
        )

        rng = np.random.default_rng(42)
        indices = rng.permutation(len(image_paths))

        # Собираем признаки из разных изображений, не храня
        # все дескрипторы датасета в оперативной памяти.
        count = min(len(image_paths), limit)
        per_image = max(1, limit // count)

        samples = []
        total = 0

        for idx in indices[:count]:
            desc = self._extract_descriptors(image_paths[idx])

            if len(desc) > per_image:
                rows = rng.choice(
                    len(desc), size=per_image, replace=False
                )
                desc = desc[rows]

            if len(desc) > 0:
                samples.append(desc)
                total += len(desc)

        # При небольшом числе дескрипторов пробуем дополнительно
        # взять признаки, которые не попали в первую выборку.
        if total < self.n_clusters:
            samples = []
            total = 0

            for idx in indices:
                desc = self._extract_descriptors(image_paths[idx])
                remaining = limit - total

                if len(desc) > remaining:
                    rows = rng.choice(
                        len(desc), size=remaining, replace=False
                    )
                    desc = desc[rows]

                if len(desc) > 0:
                    samples.append(desc)
                    total += len(desc)

                if total >= limit:
                    break

        if total < self.n_clusters:
            raise ValueError(
                f"Найдено {total} дескрипторов, "
                f"но для K-means требуется минимум {self.n_clusters}."
            )

        return np.vstack(samples)

    def _descriptors_to_histogram(
        self, descriptors: np.ndarray
    ) -> np.ndarray:
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.n_clusters, dtype=np.float32)

        words = self.kmeans.predict(descriptors)

        hist = np.bincount(
            words, minlength=self.n_clusters
        ).astype(np.float32)

        norm = np.linalg.norm(hist)
        if norm > 0:
            hist /= norm

        return hist

    def compute_histogram(self, image: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена.")

        descriptors = self.extractor.detect_and_compute(image)
        return self._descriptors_to_histogram(descriptors)

    def _build_histograms(self, image_paths: List[str]) -> np.ndarray:
        histograms = []

        for idx, path in enumerate(image_paths):
            desc = self._extract_descriptors(path)
            histograms.append(self._descriptors_to_histogram(desc))

            if (idx + 1) % 200 == 0 or idx + 1 == len(image_paths):
                logger.info(
                    "Обработано изображений: %d / %d",
                    idx + 1, len(image_paths),
                )

        return np.asarray(histograms, dtype=np.float32)

    def fit(
        self,
        image_paths: List[str],
        labels: List[int],
        class_names: List[str],
    ) -> None:
        if not image_paths or len(image_paths) != len(labels):
            raise ValueError("Пути к изображениям и метки не совпадают.")
        if len(set(labels)) < 2:
            raise ValueError("Для обучения нужны минимум два класса.")

        self.is_fitted = False
        self.class_names = list(class_names)

        logger.info("Шаг 1/3: Извлечение дескрипторов")
        sample = self._sample_descriptors(image_paths)
        logger.info(
            "Выборка для K-means: %d x %d",
            sample.shape[0], sample.shape[1],
        )

        logger.info("Шаг 2/3: Построение словаря визуальных слов")
        self.kmeans.fit(sample)
        del sample

        logger.info("Шаг 3/3: Построение гистограмм и обучение")
        X_hist = self._build_histograms(image_paths)
        self.classifier.fit(X_hist, labels)

        self.is_fitted = True
        logger.info("Обучение завершено.")

    def predict_batch(self, image_paths: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена.")

        if not image_paths:
            return np.empty(0, dtype=int)

        X_hist = self._build_histograms(image_paths)
        return self.classifier.predict(X_hist)

    def predict(
        self, image: np.ndarray
    ) -> Tuple[int, str, np.ndarray]:
        hist = self.compute_histogram(image)

        pred_id = int(
            self.classifier.predict(hist.reshape(1, -1))[0]
        )
        pred_name = self.class_names[pred_id]

        return pred_id, pred_name, hist

    def save_model(self, path: str) -> None:
        if not self.is_fitted:
            raise RuntimeError("Нельзя сохранить необученную модель.")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        payload = {
            "extractor_name": self.extractor_name,
            "n_clusters": self.n_clusters,
            "classifier_name": self.classifier_name,
            "max_descriptors": self.max_descriptors,
            "weights_path": self.weights_path,
            "feature_signature": self.feature_signature,
            "kmeans": self.kmeans,
            "classifier": self.classifier,
            "class_names": self.class_names,
            "is_fitted": self.is_fitted,
        }

        joblib.dump(payload, path)
        logger.info("Модель сохранена: %s", os.path.abspath(path))

    @classmethod
    def load_model(cls, path: str) -> "BagOfWords":
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Файл модели не найден: {path}")

        payload = joblib.load(path)
        name = payload["extractor_name"]

        if (
            name in ("resnet18", "mobilenet_v2")
            and payload.get("feature_signature") is None
        ):
            raise ValueError(
                "Старая CNN-модель. Запустите обучение заново."
            )

        obj = cls(
            extractor_name=name,
            n_clusters=payload["n_clusters"],
            classifier_name=payload["classifier_name"],
            max_descriptors=payload.get("max_descriptors", 200_000),
            weights_path=payload.get("weights_path"),
        )

        if obj.feature_signature != payload.get("feature_signature"):
            raise ValueError(
                "Слои, настройки или веса CNN отличаются от обучающих."
            )

        obj.kmeans = payload["kmeans"]
        obj.classifier = payload["classifier"]
        obj.class_names = payload["class_names"]
        obj.is_fitted = payload["is_fitted"]

        if obj.kmeans.n_features_in_ != obj.extractor.descriptor_dim:
            raise ValueError(
                "Размерность словаря не совпадает с дескрипторами. "
                "Запустите обучение заново."
            )

        logger.info("Модель загружена: %s", os.path.abspath(path))
        return obj
