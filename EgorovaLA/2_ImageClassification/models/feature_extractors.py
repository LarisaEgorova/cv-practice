import os
import logging
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

logger = logging.getLogger(__name__)


class FeatureExtractor(ABC):
    """Абстрактный класс для извлечения локальных дескрипторов из изображения."""

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """
        Принимает BGR-изображение (np.ndarray).
        Возвращает матрицу дескрипторов формы (N, D) типа float32.
        """
        pass

    @property
    @abstractmethod
    def descriptor_dim(self) -> int:
        pass

    @staticmethod
    def create(method: str, **kwargs) -> "FeatureExtractor":
        """Фабричный метод создания экстрактора по имени."""
        name = method.lower()
        if name == "sift":
            return SIFTExtractor(**kwargs)
        elif name == "orb":
            return ORBExtractor(**kwargs)
        elif name == "akaze":
            return AKAZEExtractor(**kwargs)
        elif name == "resnet18":
            return ResNet18Extractor(**kwargs)
        elif name == "mobilenet_v2":
            return MobileNetV2Extractor(**kwargs)
        else:
            raise ValueError(
                f"Неизвестный метод извлечения признаков: '{method}'. "
                f"Доступны: sift, orb, akaze, resnet18, mobilenet_v2"
            )


class ClassicalExtractor(FeatureExtractor):
    """Базовый класс для классических дескрипторов OpenCV."""

    def __init__(self, detector, dim: int):
        self._detector = detector
        self._dim = dim

    @property
    def descriptor_dim(self) -> int:
        return self._dim

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, descriptors = self._detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return np.zeros((1, self._dim), dtype=np.float32)
        return descriptors.astype(np.float32)


class SIFTExtractor(ClassicalExtractor):
    def __init__(self, nfeatures: int = 500, **_):
        super().__init__(cv2.SIFT_create(nfeatures=nfeatures), dim=128)


class ORBExtractor(ClassicalExtractor):
    def __init__(self, nfeatures: int = 500, **_):
        super().__init__(cv2.ORB_create(nfeatures=nfeatures), dim=32)


class AKAZEExtractor(ClassicalExtractor):
    def __init__(self, **_):
        super().__init__(cv2.AKAZE_create(), dim=61)


class CnnExtractorBase(FeatureExtractor):
    """Базовый класс для извлечения локальных признаков с заданного слоя CNN (PyTorch)."""

    def __init__(
        self,
        model: nn.Module,
        feature_layer: nn.Module,
        dim: int,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dim = dim
        self.model = model.to(self.device).eval()
        self._features: Optional[torch.Tensor] = None

        feature_layer.register_forward_hook(self._hook_fn)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _hook_fn(self, _module, _inputs, output):
        self._features = output.detach()

    @property
    def descriptor_dim(self) -> int:
        return self._dim

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _ = self.model(tensor)

        # Карта признаков (1, C, H, W) -> локальные дескрипторы (H*W, C)
        fmap = self._features.squeeze(0)  # (C, H, W)
        c, h, w = fmap.shape
        descriptors = fmap.permute(1, 2, 0).reshape(h * w, c).cpu().numpy()
        return descriptors.astype(np.float32)


def _load_weights(model: nn.Module, weights_path: str) -> None:
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict, strict=True)
        logger.info("Загружены локальные веса: %s", weights_path)
    else:
        logger.warning("Локальный файл весов %s не найден.", weights_path)


class ResNet18Extractor(CnnExtractorBase):
    """Извлечение признаков с последнего свёрточного блока layer4 ResNet-18 (512 каналов, 7x7 = 49 дескрипторов)."""

    def __init__(self, weights_path: str = "models/resnet18.pth", device: Optional[str] = None, **_):
        if os.path.exists(weights_path):
            model = models.resnet18(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        super().__init__(model=model, feature_layer=model.layer4, dim=512, device=device)


class MobileNetV2Extractor(CnnExtractorBase):
    """Извлечение признаков с последнего блока features MobileNetV2 (1280 каналов, 7x7 = 49 дескрипторов)."""

    def __init__(self, weights_path: str = "models/mobilenet_v2.pth", device: Optional[str] = None, **_):
        if os.path.exists(weights_path):
            model = models.mobilenet_v2(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        super().__init__(model=model, feature_layer=model.features[-1], dim=1280, device=device)