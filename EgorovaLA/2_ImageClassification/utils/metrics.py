import os
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from typing import List, Optional

logger = logging.getLogger(__name__)


def compute_and_show_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> float:
    if class_names is None:
        n_cls = max(max(y_true), max(y_pred)) + 1
        class_names = [f"Class {i}" for i in range(n_cls)]

    labels = list(range(len(class_names)))
    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))

    logger.info("Точность (accuracy): %.4f (%.2f%%)", accuracy, accuracy * 100)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    logger.info("\nПодробный отчёт:\n%s", report)

    if save_path:
        try:
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            size = max(6, int(len(class_names) * 0.5))
            plt.figure(figsize=(size, size - 1))
            sns.heatmap(
                cm,
                annot=(len(class_names) <= 15),
                fmt="d",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
            )
            plt.title("Confusion Matrix")
            plt.ylabel("True Class")
            plt.xlabel("Predicted Class")
            plt.xticks(rotation=45, ha="right", fontsize=8)
            plt.yticks(fontsize=8)
            plt.tight_layout()

            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("Матрица рассогласования сохранена: %s", os.path.abspath(save_path))
        except Exception as e:
            logger.warning("Не удалось сохранить матрицу рассогласования: %s", e)

    return accuracy