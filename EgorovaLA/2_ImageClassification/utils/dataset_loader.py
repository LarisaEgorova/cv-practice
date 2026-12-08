import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DataLoader(ABC):
    """Абстрактный интерфейс для загрузки наборов данных."""

    @abstractmethod
    def load(
        self, split: str = "trainval"
    ) -> Tuple[List[str], List[int], List[str]]:
        """
        Возвращает:
            image_paths: список путей к изображениям
            labels: список целочисленных меток классов
            class_names: отсортированный список названий классов
        """
        pass


class ArchitectureDataLoader(DataLoader):
    """Загрузчик набора данных архитектурных сооружений (NNSUDataset + ExtDataset)."""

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
        self.selected_classes = set(selected_classes) if selected_classes else None
        self.max_per_class = max_per_class

    def load(
        self, split: str = "trainval"
    ) -> Tuple[List[str], List[int], List[str]]:
        split_dir = os.path.join(self.data_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Директория выборки не найдена: {split_dir}")

        class_to_files: Dict[str, List[str]] = {}

        for subset in self.subsets:
            subset_dir = os.path.join(split_dir, subset)
            if not os.path.isdir(subset_dir):
                logger.warning("Поддиректория %s не найдена, пропускаем.", subset_dir)
                continue

            for class_dir in sorted(os.listdir(subset_dir)):
                full_class_dir = os.path.join(subset_dir, class_dir)
                if not os.path.isdir(full_class_dir):
                    continue
                if self.exclude_other and class_dir == "00_Other":
                    continue
                if self.selected_classes and class_dir not in self.selected_classes:
                    continue

                for fname in sorted(os.listdir(full_class_dir)):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in IMAGE_EXTENSIONS:
                        class_to_files.setdefault(class_dir, []).append(
                            os.path.join(full_class_dir, fname)
                        )

        if not class_to_files:
            raise RuntimeError(f"Не найдено ни одного изображения в {split_dir}")

        class_names = sorted(class_to_files.keys())
        image_paths: List[str] = []
        labels: List[int] = []

        for label_id, cname in enumerate(class_names):
            files = class_to_files[cname]
            if self.max_per_class is not None:
                files = files[: self.max_per_class]
            image_paths.extend(files)
            labels.extend([label_id] * len(files))

        logger.info(
            "Загружена выборка '%s': %d изображений, %d классов.",
            split,
            len(image_paths),
            len(class_names),
        )
        return image_paths, labels, class_names