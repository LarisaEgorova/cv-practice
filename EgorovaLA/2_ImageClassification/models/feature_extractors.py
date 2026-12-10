import os
import logging
import hashlib
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

logger = logging.getLogger(__name__)


class FeatureExtractor(ABC):
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def descriptor_dim(self) -> int:
        pass

    @staticmethod
    def create(method: str, **kwargs) -> "FeatureExtractor":
        name = method.lower()

        if name == "sift":
            return SIFTExtractor(**kwargs)
        elif name == "orb":
            return ORBExtractor(**kwargs)
        elif name == "resnet18":
            return ResNet18Extractor(**kwargs)
        elif name == "mobilenet_v2":
            return MobileNetV2Extractor(**kwargs)

        raise ValueError(f"Неизвестный метод: {method}")


class ClassicalExtractor(FeatureExtractor):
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
            return np.empty((0, self._dim), dtype=np.float32)

        return descriptors.astype(np.float32)


class SIFTExtractor(ClassicalExtractor):
    def __init__(self, nfeatures: int = 500, **_):
        super().__init__(cv2.SIFT_create(nfeatures=nfeatures), dim=128)


class ORBExtractor(ClassicalExtractor):
    def __init__(self, nfeatures: int = 500, **_):
        super().__init__(cv2.ORB_create(nfeatures=nfeatures), dim=32)

class CnnExtractorBase(FeatureExtractor):
    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
    ):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device).eval()
        self.grid_size = (7, 7)

        self._features = {}
        self._hooks = []
        self._layer_names = []
        self._dim = 0

        for name, layer in self.model.named_modules():
            if isinstance(layer, nn.Conv2d):
                self._layer_names.append(name)
                self._dim += layer.out_channels

                handle = layer.register_forward_hook(
                    self._make_hook(name)
                )
                self._hooks.append(handle)

        if not self._layer_names:
            raise RuntimeError("В модели нет свёрточных слоёв.")

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # Контроль совпадения весов при train, test и predict.
        weights_hash = hashlib.sha256()
        for name, tensor in self.model.state_dict().items():
            weights_hash.update(name.encode("utf-8"))
            weights_hash.update(tensor.cpu().numpy().tobytes())

        self.feature_signature = {
            "version": "all_conv_pool_l2_v1",
            "layers": self._layer_names.copy(),
            "grid_size": self.grid_size,
            "descriptor_dim": self._dim,
            "weights_hash": weights_hash.hexdigest(),
        }

        logger.info(
            "CNN: %d свёрточных слоёв, размерность %d",
            len(self._layer_names),
            self._dim,
        )

    def _make_hook(self, name):
        def hook(_module, _inputs, output):
            fmap = output.detach()
            fmap = F.adaptive_avg_pool2d(fmap, self.grid_size)
            fmap = F.normalize(fmap, p=2, dim=1)
            self._features[name] = fmap

        return hook

    @property
    def descriptor_dim(self) -> int:
        return self._dim

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        self._features.clear()

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        try:
            with torch.no_grad():
                self.model(tensor)

            for name in self._layer_names:
                if name not in self._features:
                    raise RuntimeError(f"Хук не сработал: {name}")

            feature_maps = [
                self._features[name]
                for name in self._layer_names
            ]

            combined = torch.cat(feature_maps, dim=1)
            fmap = combined.squeeze(0)
            c, h, w = fmap.shape

            descriptors = fmap.permute(1, 2, 0).reshape(h * w, c)
            return descriptors.cpu().numpy().astype(np.float32)

        finally:
            self._features.clear()

    def close(self):
        for handle in self._hooks:
            handle.remove()

        self._hooks.clear()
        self._features.clear()


def _load_weights(model: nn.Module, weights_path: str) -> None:
    state_dict = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
    )

    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    model.load_state_dict(state_dict, strict=True)
    logger.info("Загружены локальные веса: %s", weights_path)


def _find_weights(weights_path, default_path):
    if weights_path is not None:
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Файл весов не найден: {weights_path}")
        return os.path.abspath(weights_path)

    if os.path.isfile(default_path):
        return os.path.abspath(default_path)

    return None


class ResNet18Extractor(CnnExtractorBase):
    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        **_,
    ):
        self.weights_path = _find_weights(
            weights_path, "models/resnet18.pth"
        )

        if self.weights_path is not None:
            model = models.resnet18(weights=None)
            _load_weights(model, self.weights_path)
        else:
            model = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT
            )

        super().__init__(model=model, device=device)


class MobileNetV2Extractor(CnnExtractorBase):
    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        **_,
    ):
        self.weights_path = _find_weights(
            weights_path, "models/mobilenet_v2.pth"
        )

        if self.weights_path is not None:
            model = models.mobilenet_v2(weights=None)
            _load_weights(model, self.weights_path)
        else:
            model = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.DEFAULT
            )

        super().__init__(model=model, device=device)
