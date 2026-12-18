from pathlib import Path


def load_ground_truth(path):
    truth = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            frame, label, x1, y1, x2, y2 = line.split()
            frame_id = int(frame)
            box = tuple(map(int, (x1, y1, x2, y2)))
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError
        except ValueError:
            raise ValueError(f"Ошибка разметки в строке {number}: {line}") from None
        truth.setdefault(frame_id, [])
        if label.upper() == "CAR":
            truth[frame_id].append(box)
    return truth


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def calculate_frame_stats(detections, truth, threshold):
    remaining = list(truth)
    tp = 0
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        if not remaining:
            break
        overlaps = [iou(detection.box, box) for box in remaining]
        best = max(overlaps)
        if best >= threshold:
            remaining.pop(overlaps.index(best))
            tp += 1
    return tp, len(detections) - tp, len(remaining)


def calculate_metrics(tp, fp, fn):
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return tpr, fdr


def evaluate_dataset(results, ground_truth, threshold):
    tp = fp = fn = frames = 0
    for frame_id, detections in results:
        truth = ground_truth.get(frame_id, [])
        hits, false_alarms, misses = calculate_frame_stats(detections, truth, threshold)
        tp += hits
        fp += false_alarms
        fn += misses
        frames += 1
    tpr, fdr = calculate_metrics(tp, fp, fn)
    return frames, tp, fp, fn, tpr, fdr
