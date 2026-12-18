import argparse
import logging
from pathlib import Path

import cv2

from detector import YoloDetector, draw_rectangles, read_classnames
from frames import FrameReader, FrameWriter, IMAGE_TYPES, VIDEO_TYPES, read_image
from metrics import evaluate_dataset, load_ground_truth


ROOT = Path(__file__).resolve().parent


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Поиск автомобилей с помощью OpenCV DNN.")
    parser.add_argument("mode", choices=["image", "sequence", "validate"])
    parser.add_argument("--input", type=Path, required=True, help="Изображение, видео или папка кадров")
    parser.add_argument("--model", choices=["yolov5n", "yolov8n", "yolo11n"], default="yolov8n")
    parser.add_argument("--weights", type=Path, help="Путь к файлу ONNX выбранной модели")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("--annotations", type=Path, help="Файл разметки для validate")
    parser.add_argument("--output", type=Path, help="Папка результата или файл .mp4/.avi для последовательности")
    parser.add_argument("--show", action="store_true", help="Показать кадры в окне OpenCV")
    parser.add_argument("--confidence", type=float, default=0.25, help="Порог уверенности сети")
    parser.add_argument("--nms", type=float, default=0.45, help="Порог удаления дубликатов")
    parser.add_argument("--iou", type=float, default=0.5, help="Порог совпадения с разметкой")
    parser.add_argument("--batch-size", type=int, default=4, help="Сколько кадров читать за раз")
    parser.add_argument("--first-id", type=int, help="Нумеровать кадры подряд с указанного номера")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Входной путь не найден: {args.input}")
    single = args.input.is_file() and args.input.suffix.lower() in IMAGE_TYPES
    if (args.mode == "image") != single:
        parser.error("Для изображения выберите image, для видео или папки — sequence либо validate.")
    if args.mode == "validate" and not args.annotations:
        parser.error("Для validate нужен --annotations.")
    if args.batch_size < 1:
        parser.error("--batch-size должен быть больше нуля.")
    if not (0 <= args.confidence < 1 and 0 <= args.nms <= 1 and 0 < args.iou <= 1):
        parser.error("Допустимые пороги: confidence [0, 1), nms [0, 1], iou (0, 1].")
    return args


def print_detections(name, detections):
    print(f"{name}: CAR = {len(detections)}")
    for item in detections:
        print(f"  {item.label} {item.score:.3f}  {item.box}")


def output_path(args):
    path = args.output
    if path is None:
        return None
    video_file = path.suffix.lower() in VIDEO_TYPES and not path.is_dir()
    if args.mode == "image" and video_file:
        raise ValueError("Для результата обработки изображения укажите папку.")
    if not video_file and args.input.is_file() and args.mode != "image":
        path = path / (args.input.stem + "_detected.mp4")
    if path.resolve() == args.input.resolve():
        raise ValueError("Для записи укажите отдельный выходной путь.")
    if args.mode == "image" and (path / args.input.name).resolve() == args.input.resolve():
        raise ValueError("Выходная папка совпадает с папкой исходного изображения.")
    return path


def visualize(name, frame, detections, writer, show, delay):
    if writer or show:
        image = draw_rectangles(frame, detections)
        if writer:
            writer.write_batch([(name, image)])
        if show:
            cv2.imshow("CAR", image)
            cv2.waitKey(delay)


def image_inference_pipeline(model, args):
    frame = read_image(args.input)
    detections = model.detect(frame)
    print_detections(args.input.name, detections)
    path = output_path(args)
    writer = FrameWriter.create(path) if path else None
    try:
        visualize(args.input.name, frame, detections, writer, args.show, 0)
    finally:
        if writer:
            writer.release()
    return detections


def video_inference_pipeline(model, args):
    path = output_path(args)
    reader = FrameReader.create(args.input, args.first_id)
    writer = None
    count = 0
    try:
        if path:
            writer = FrameWriter.create(path, reader.fps)
        for batch in reader.batches(args.batch_size):
            for frame_id, name, frame in batch:
                detections = model.detect(frame)
                if args.mode == "sequence":
                    print_detections(name, detections)
                visualize(name, frame, detections, writer, args.show, 1)
                count += 1
                if count % 100 == 0:
                    logging.info("Обработано кадров: %d", count)
                yield frame_id, detections
    finally:
        reader.release()
        if writer:
            writer.release()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = cli_argument_parser()
    weights = args.weights or ROOT / "models" / (args.model + ".onnx")
    try:
        if not weights.is_file():
            raise FileNotFoundError(f"Файл весов не найден: {weights}")
        model = YoloDetector(args.model, weights, read_classnames(args.classes), args.confidence, args.nms)
        logging.info("Модель %s, вход %s", args.model, args.input)
        if args.mode == "image":
            image_inference_pipeline(model, args)
        elif args.mode == "sequence":
            for _ in video_inference_pipeline(model, args):
                pass
        else:
            truth = load_ground_truth(args.annotations)
            results = video_inference_pipeline(model, args)
            frames, tp, fp, fn, tpr, fdr = evaluate_dataset(results, truth, args.iou)
            print(f"Frames={frames}  TP={tp}  FP={fp}  FN={fn}")
            print(f"TPR={tpr:.4f}  FDR={fdr:.4f}")
    except (OSError, ValueError, cv2.error) as error:
        logging.error("Ошибка: %s", error)
        return 1
    finally:
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
