import argparse
import csv
import logging
import os
import sys

from models.bow_model import BagOfWords
from models.feature_extractors import CnnExtractorBase, FeatureExtractor
from utils.dataset_loader import ArchitectureDataLoader
from utils.image_utils import (
    plot_histogram,
    read_image,
    visualize_image_with_histogram,
)
from utils.metrics import compute_and_show_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def cli_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Классификация изображений методом Bag of Visual Words (OpenCV + PyTorch)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "test", "predict"],
        help="Режим запуска приложения",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        help="Путь для сохранения (train) или загрузки (test/predict) модели (.pkl)",
    )
    parser.add_argument(
        "--list_layers",
        action="store_true",
        help="Вывести все доступные имена слоёв выбранной CNN-модели и выйти",
    )

    parser.add_argument("--data_dir", type=str, help="Корневая директория датасета (содержит trainval и test)")
    parser.add_argument("--max_per_class", type=int, default=None, help="Ограничение числа фото на класс")
    parser.add_argument("--include_other", action="store_true", help="Включить папку 00_Other в выборку")

    parser.add_argument(
        "--extractor",
        type=str,
        default="efficientnet_b0",
        choices=["sift", "orb", "akaze", "resnet18", "mobilenet_v2", "efficientnet_b0", "efficientnet_v2_s"],
        help="Метод извлечения признаков",
    )
    parser.add_argument(
        "--layer",
        type=str,
        default=None,
        help="Имя слоя CNN для извлечения признаков (например: features.6, features.8, layer3, layer4)",
    )
    parser.add_argument("--n_clusters", type=int, default=100, help="Размер словаря визуальных слов (K)")
    parser.add_argument(
        "--classifier",
        type=str,
        default="svm",
        choices=["svm", "rf", "logreg"],
        help="Классификатор поверх BoW-гистограмм",
    )
    parser.add_argument("--weights_path", type=str, default=None, help="Путь к локальным весам CNN (.pth)")

    parser.add_argument("--results_csv", type=str, default=None, help="Путь для сохранения таблицы предсказаний (.csv)")
    parser.add_argument("--cm_path", type=str, default=None, help="Путь для сохранения матрицы рассогласования (.png)")

    parser.add_argument("--image_path", type=str, help="Путь к изображению для классификации")
    parser.add_argument("--hist_save", type=str, default=None, help="Путь для сохранения графика BoW-гистограммы")
    parser.add_argument("--vis_save", type=str, default="prediction_result.png", help="Путь для сохранения изображения с гистограммой")
    parser.add_argument("--show", action="store_true", help="Показать графики в окне matplotlib")

    return parser


def run_train(args: argparse.Namespace) -> None:
    if not args.data_dir:
        raise ValueError("Для режима 'train' необходимо указать --data_dir")

    loader = ArchitectureDataLoader(
        data_root=args.data_dir,
        exclude_other=not args.include_other,
        max_per_class=args.max_per_class,
    )
    train_paths, train_labels, class_names = loader.load(split="trainval")

    model = BagOfWords(
        extractor_name=args.extractor,
        n_clusters=args.n_clusters,
        classifier_name=args.classifier,
        weights_path=args.weights_path,
        layer_name=args.layer,
    )
    model.fit(train_paths, train_labels, class_names)
    model.save_model(args.model_path)


def run_test(args: argparse.Namespace) -> None:
    if not args.data_dir:
        raise ValueError("Для режима 'test' необходимо указать --data_dir")

    model = BagOfWords.load_model(args.model_path)
    loader = ArchitectureDataLoader(
        data_root=args.data_dir,
        exclude_other=not args.include_other,
        selected_classes=model.class_names,
        max_per_class=args.max_per_class,
    )
    test_paths, test_labels, class_names = loader.load(split="test")

    preds = model.predict_batch(test_paths)
    compute_and_show_metrics(
        y_true=test_labels,
        y_pred=preds.tolist(),
        class_names=class_names,
        save_path=args.cm_path,
    )

    if args.results_csv:
        os.makedirs(os.path.dirname(args.results_csv) or ".", exist_ok=True)
        with open(args.results_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "true_class", "predicted_class", "correct"])
            for path, y_t, y_p in zip(test_paths, test_labels, preds):
                writer.writerow([path, class_names[y_t], class_names[y_p], int(y_t == y_p)])
        logger.info("Результаты тестирования сохранены: %s", os.path.abspath(args.results_csv))


def run_predict(args: argparse.Namespace) -> None:
    if not args.image_path:
        raise ValueError("Для режима 'predict' необходимо указать --image_path")

    model = BagOfWords.load_model(args.model_path)
    image = read_image(args.image_path)
    pred_id, pred_name, hist = model.predict(image)

    logger.info("Предсказанный класс: %s (id=%d)", pred_name, pred_id)

    if args.hist_save:
        plot_histogram(hist, title=f"BoW Histogram ({pred_name})", save_path=args.hist_save, show=args.show)
        logger.info("Гистограмма сохранена: %s", os.path.abspath(args.hist_save))

    if args.vis_save or args.show:
        visualize_image_with_histogram(
            image=image,
            histogram=hist,
            predicted_class=pred_name,
            save_path=args.vis_save,
            show=args.show,
        )
        if args.vis_save:
            logger.info("Визуализация сохранена: %s", os.path.abspath(args.vis_save))


def main() -> None:
    parser = cli_argument_parser()
    args = parser.parse_args()

    try:
        if args.list_layers:
            kwargs = {"weights_path": args.weights_path} if args.weights_path else {}
            extractor = FeatureExtractor.create(args.extractor, **kwargs)
            if not isinstance(extractor, CnnExtractorBase):
                logger.info("Метод '%s' не является нейросетью и не имеет слоёв.", args.extractor)
                return
            layers = extractor.get_available_layers()
            print(f"Доступные слои для {args.extractor} ({len(layers)}):")
            for name in layers:
                print(f"  {name}")
            return

        if not args.mode or not args.model_path:
            raise ValueError("Необходимо указать --mode и --model_path")

        if args.mode == "train":
            run_train(args)
        elif args.mode == "test":
            run_test(args)
        elif args.mode == "predict":
            run_predict(args)
    except Exception as e:
        logger.error("Критическая ошибка выполнения: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
