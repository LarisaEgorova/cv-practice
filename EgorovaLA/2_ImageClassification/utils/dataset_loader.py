import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DataLoader(ABC):
    @abstractmethod
    def load(
        self, split: str = "trainval"
    ) -> Tuple[List[str], List[int], List[str]]:
        pass


class ArchitectureDataLoader(DataLoader):
    def __init__(
        self,
        data_root: str,
        subsets: Tuple[str, ...] = ("NNSUDataset", "ExtDataset"),
        exclude_other: bool = True,
        selected_classes: Optional[List[str]] = None,
        max_per_class: Optional[int] = None,
    ):
        self.data_root = data_root
        self.subsets = subsets
        self.exclude_other = exclude_other

        # Список сохраняет исходный порядок классов из train.
        self.selected_classes = (
            list(selected_classes)
            if selected_classes is not None
            else None
        )

        if max_per_class is not None and max_per_class < 1:
            raise ValueError("max_per_class должно быть положительным.")

        self.max_per_class = max_per_class

    def load(
        self, split: str = "trainval"
    ) -> Tuple[List[str], List[int], List[str]]:
        split_dir = os.path.join(self.data_root, split)

        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Директория выборки не найдена: {split_dir}"
            )

        class_to_files: Dict[str, List[str]] = {}

        for subset in self.subsets:
            subset_dir = os.path.join(split_dir, subset)

            if not os.path.isdir(subset_dir):
                logger.warning(
                    "Поддиректория %s не найдена, пропускаем.",
                    subset_dir,
                )
                continue

            for class_dir in sorted(os.listdir(subset_dir)):
                full_class_dir = os.path.join(subset_dir, class_dir)

                if not os.path.isdir(full_class_dir):
                    continue

                if self.selected_classes is not None:
                    if class_dir not in self.selected_classes:
                        continue
                elif self.exclude_other and class_dir == "00_Other":
                    continue

                for fname in sorted(os.listdir(full_class_dir)):
                    path = os.path.join(full_class_dir, fname)
                    ext = os.path.splitext(fname)[1].lower()

                    if os.path.isfile(path) and ext in IMAGE_EXTENSIONS:
                        class_to_files.setdefault(class_dir, []).append(path)

        if not class_to_files:
            raise RuntimeError(
                f"Не найдено ни одного изображения в {split_dir}"
            )

        if self.selected_classes is None:
            class_names = sorted(class_to_files.keys())
        else:
            class_names = self.selected_classes.copy()

        image_paths: List[str] = []
        labels: List[int] = []

        for label_id, cname in enumerate(class_names):
            files = class_to_files.get(cname, [])

            if self.max_per_class is not None:
                files = files[:self.max_per_class]

            if not files:
                logger.warning("Нет изображений класса: %s", cname)

            image_paths.extend(files)
            labels.extend([label_id] * len(files))

        logger.info(
            "Загружена выборка '%s': %d изображений, %d классов.",
            split, len(image_paths), len(class_names),
        )

        return image_paths, labels, class_names
