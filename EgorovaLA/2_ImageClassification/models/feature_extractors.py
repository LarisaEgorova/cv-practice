import os
import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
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
        elif name == "akaze":
            return AKAZEExtractor(**kwargs)
        elif name == "resnet18":
            return ResNet18Extractor(**kwargs)
        elif name == "mobilenet_v2":
            return MobileNetV2Extractor(**kwargs)
        elif name == "efficientnet_b0":
            return EfficientNetB0Extractor(**kwargs)
        elif name == "efficientnet_v2_s":
            return EfficientNetV2SExtractor(**kwargs)
        else:
            raise ValueError(
                f"Неизвестный метод: '{method}'. "
                f"Доступны: sift, orb, akaze, resnet18, mobilenet_v2, efficientnet_b0, efficientnet_v2_s"
            )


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
    def __init__(
        self,
        model: nn.Module,
        layer_name: str,
        input_size: int = 224,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer_name = layer_name
        self.input_size = input_size
        self.model = model.to(self.device).eval()
        self._features: Optional[torch.Tensor] = None

        modules = dict(self.model.named_modules())
        if layer_name not in modules:
            available = [name for name in modules.keys() if name]
            raise ValueError(
                f"Слой '{layer_name}' не найден. "
                f"Доступно слоёв: {len(available)}. Примеры: {available[:15]}"
            )

        target_layer = modules[layer_name]
        target_layer.register_forward_hook(self._hook_fn)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self._dim = self._infer_descriptor_dim()
        logger.info("CNN слой '%s' подключен через хук (dim=%d)", layer_name, self._dim)

    def _hook_fn(self, _module, _inputs, output):
        self._features = output.detach()

    def _infer_descriptor_dim(self) -> int:
        dummy = torch.zeros(1, 3, self.input_size, self.input_size, device=self.device)
        with torch.no_grad():
            _ = self.model(dummy)
        desc = self._tensor_to_descriptors(self._features)
        return int(desc.shape[1])

    @staticmethod
    def _tensor_to_descriptors(tensor: torch.Tensor) -> np.ndarray:
        if tensor.ndim == 4:
            fmap = tensor.squeeze(0)
            c, h, w = fmap.shape
            desc = fmap.permute(1, 2, 0).reshape(h * w, c)
        else:
            desc = tensor.reshape(1, -1)

        desc = desc.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(desc, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return desc / norms

    def get_available_layers(self) -> List[str]:
        return [name for name, _ in self.model.named_modules() if name]

    @property
    def descriptor_dim(self) -> int:
        return self._dim

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _ = self.model(tensor)

        return self._tensor_to_descriptors(self._features)


def _load_weights(model: nn.Module, weights_path: str) -> None:
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict, strict=True)
        logger.info("Загружены локальные веса: %s", weights_path)
    else:
        logger.warning("Локальный файл весов %s не найден.", weights_path)


class EfficientNetB0Extractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = "models/efficientnet_b0.pth",
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.efficientnet_b0(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "features.8", input_size=320, device=device)


class EfficientNetV2SExtractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = "models/efficientnet_v2_s.pth",
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.efficientnet_v2_s(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "features.7", input_size=384, device=device)


class ResNet18Extractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = "models/resnet18.pth",
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.resnet18(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "layer4", input_size=224, device=device)


class MobileNetV2Extractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = "models/mobilenet_v2.pth",
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.mobilenet_v2(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "features.18", input_size=224, device=device)
