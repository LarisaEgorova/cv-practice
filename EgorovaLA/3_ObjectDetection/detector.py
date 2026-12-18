from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def read_classnames(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return [line.strip().lower() for line in lines if line.strip()]


@dataclass
class Detection:
    box: tuple  # (x1, y1, x2, y2) на исходном кадре
    score: float
    label: str = "CAR"


class Image:
    def __init__(self, frame, size):
        self.height, self.width = frame.shape[:2]
        width, height = size
        scale = min(width / self.width, height / self.height)
        new_w = max(1, round(self.width * scale))
        new_h = max(1, round(self.height * scale))
        self.scale_x = new_w / self.width
        self.scale_y = new_h / self.height
        self.left = (width - new_w) // 2
        self.top = (height - new_h) // 2

        canvas = np.full((height, width, 3), 114, dtype=np.uint8)
        canvas[self.top:self.top + new_h, self.left:self.left + new_w] = cv2.resize(frame, (new_w, new_h))
        self.blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)

    def original_box(self, coords):
        cx, cy, w, h = coords
        x1 = max(0, round((cx - w / 2 - self.left) / self.scale_x))
        y1 = max(0, round((cy - h / 2 - self.top) / self.scale_y))
        x2 = min(self.width, round((cx + w / 2 - self.left) / self.scale_x))
        y2 = min(self.height, round((cy + h / 2 - self.top) / self.scale_y))
        return x1, y1, x2, y2


class ModelWrapper(ABC):
    def __init__(self, weights):
        self.net = cv2.dnn.readNetFromONNX(str(weights))

    @abstractmethod
    def set_input(self, frame):
        pass

    def inference(self):
        return self.net.forward()

    @abstractmethod
    def process_output(self, output, image):
        pass

    def detect(self, frame):
        image = self.set_input(frame)
        output = self.inference()
        return self.process_output(output, image)


class YoloDetector(ModelWrapper):
    def __init__(self, name, weights, classes, confidence, nms):
        super().__init__(weights)
        self.name = name
        self.size = (640, 640) if name == "yolov5n" else (640, 480)
        self.class_count = len(classes)
        if "car" not in classes:
            raise ValueError("В списке классов отсутствует car.")
        self.car_id = classes.index("car")
        self.confidence = confidence
        self.nms = nms

    def set_input(self, frame):
        image = Image(frame, self.size)
        self.net.setInput(image.blob)
        return image

    def car_candidates(self, output):
        # По одной строке на кандидата. Первые четыре числа задают рамку.
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Ожидался выход ONNX для одного кадра. Проверьте --model и --weights.")
        rows = output[0]
        if self.name == "yolov5n":
            scores = rows[:, 5:]
        else:
            rows = rows.T
            scores = rows[:, 4:]
        if scores.shape[1] != self.class_count:
            raise ValueError("Размер выхода сети не совпадает с файлом классов.")
        car_scores = scores[:, self.car_id]
        if self.name == "yolov5n":
            car_scores = rows[:, 4] * car_scores

        for i in np.flatnonzero(car_scores > self.confidence):
            if scores[i].argmax() == self.car_id:
                yield rows[i, :4], float(car_scores[i])

    def process_output(self, output, image):
        boxes = []
        detections = []
        scores = []
        for coords, score in self.car_candidates(output):
            x1, y1, x2, y2 = image.original_box(coords)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                detections.append(Detection((x1, y1, x2, y2), score))
                scores.append(score)
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.confidence, self.nms)
        return [detections[i] for i in np.asarray(keep).flatten()]


def draw_rectangles(frame, detections):
    image = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = (40, 155, 40)
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        label = f"{detection.label} {detection.score:.2f}"
        (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x = max(0, min(x1, image.shape[1] - w - 4))
        y = max(y1, h + baseline + 4)
        cv2.rectangle(image, (x, y - h - baseline - 4), (x + w + 4, y), color, -1)
        cv2.putText(image, label, (x + 2, y - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image
