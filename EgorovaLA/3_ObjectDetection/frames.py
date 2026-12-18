import re
from itertools import islice

import cv2
import numpy as np


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_TYPES = {".mp4", ".avi"}


def read_image(path):
    # imdecode также работает с кириллицей в путях на Windows.
    data = np.fromfile(path, dtype=np.uint8)
    if data.size:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is not None:
            return image
    raise ValueError(f"Не удалось прочитать изображение {path}")


class FrameReader:
    fps = 25.0

    @staticmethod
    def create(path, first_id=None):
        if path.is_dir():
            return DirectoryFrameReader(path, first_id)
        return VideoFrameReader(path, first_id)

    def batches(self, size):
        frames = iter(self)
        while True:
            batch = list(islice(frames, size))
            if not batch:
                break
            yield batch

    def release(self):
        pass


class DirectoryFrameReader(FrameReader):
    def __init__(self, path, first_id=None):
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
        if not files:
            raise ValueError(f"В папке {path} нет изображений.")
        numbers = [re.search(r"(\d+)$", p.stem) for p in files]
        if all(numbers):
            entries = sorted((int(n.group()), p) for n, p in zip(numbers, files))
            if first_id is None and len({n for n, p in entries}) != len(files):
                raise ValueError("Номера кадров повторяются. Укажите --first-id для нумерации по порядку.")
            if first_id is None:
                self.entries = entries
                return
            files = [p for n, p in entries]
        self.entries = list(enumerate(files, start=first_id or 0))

    def __iter__(self):
        for frame_id, path in self.entries:
            yield frame_id, path.name, read_image(path)


class VideoFrameReader(FrameReader):
    def __init__(self, path, first_id=None):
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise ValueError(f"Не удалось открыть видео {path}")
        fps = self.video.get(cv2.CAP_PROP_FPS)
        if np.isfinite(fps) and fps > 0:
            self.fps = fps
        self.first_id = first_id or 0

    def __iter__(self):
        frame_id = self.first_id
        while True:
            ok, frame = self.video.read()
            if not ok:
                if frame_id == self.first_id:
                    raise ValueError("Видео не содержит читаемых кадров.")
                break
            yield frame_id, f"{frame_id:06d}.jpg", frame
            frame_id += 1

    def release(self):
        self.video.release()


class FrameWriter:
    @staticmethod
    def create(path, fps=25.0):
        if not path.is_dir() and path.suffix.lower() in VIDEO_TYPES:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    def write_batch(self, batch):
        for name, image in batch:
            self.write(name, image)

    def write_all(self, batches):
        for batch in batches:
            self.write_batch(batch)

    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path):
        self.folder = path
        path.mkdir(parents=True, exist_ok=True)

    def write(self, name, image):
        path = self.folder / name
        ok, data = cv2.imencode(path.suffix, image)
        if not ok:
            raise OSError(f"Не удалось записать {path}")
        data.tofile(path)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.video = None

    def write(self, name, image):
        size = (image.shape[1], image.shape[0])
        if self.video is None:
            codec = "mp4v" if self.path.suffix.lower() == ".mp4" else "MJPG"
            self.size = size
            self.video = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if not self.video.isOpened():
                raise OSError(f"Не удалось создать видео {self.path}")
        if size != self.size:
            raise ValueError("Для записи видео все кадры должны быть одинакового размера.")
        self.video.write(image)

    def release(self):
        if self.video is not None:
            self.video.release()
