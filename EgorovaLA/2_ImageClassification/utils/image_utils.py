import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


def read_image(image_path: str) -> np.ndarray:
    """Чтение изображения в формате BGR с поддержкой Unicode-путей."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")

    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось декодировать изображение: {image_path}")
    return img


def plot_histogram(
    histogram: np.ndarray,
    title: str = "BoW Histogram",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Отрисовка BoW-гистограммы с возможностью сохранения в файл."""
    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(histogram)), histogram, width=0.8, color="steelblue")
    plt.title(title)
    plt.xlabel("Visual Word Index")
    plt.ylabel("Normalized Frequency")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def visualize_image_with_histogram(
    image: np.ndarray,
    histogram: np.ndarray,
    predicted_class: str,
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """Совместная визуализация изображения и его BoW-гистограммы."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Predicted: {predicted_class}", fontsize=12)
    axes[0].axis("off")

    axes[1].bar(np.arange(len(histogram)), histogram, width=0.8, color="darkorange")
    axes[1].set_title("Normalized BoW Histogram", fontsize=12)
    axes[1].set_xlabel("Visual Word Index")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()