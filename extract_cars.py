import cv2
import json
import math
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np


# ==========================
# 1. Загрузка ImageNet лейблов для AI
# ==========================

def load_imagenet_labels(path: Path) -> Optional[list]:
    """
    Ожидается текстовый файл imagenet_classes.txt
    со 1000 строками (классы ImageNet).
    Можно взять здесь:
    https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
    """
    if not path.exists():
        print(f"[AI] imagenet_classes.txt not found: {path}")
        print("[AI] Download from: https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt")
        return None
    with open(path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines()]
    print(f"[AI] Loaded {len(labels)} ImageNet labels")
    return labels


# ==========================
# 2. Геометрия: дуга отбойника и полосы
# ==========================

# Кривая отбойника: y = A*x^2 + B*x + C
# подобрана по твоим точкам: (0,700), (1000,840), (1920,780)
A_BAR = -0.0000681
B_BAR = 0.152
C_BAR = 700.0

# Смещения для 3 рабочих полос (от отбойника вниз по Y)
# в точке x=1000: 840 -> 890 -> 940 -> 1000
LANE_OFFSETS = [50.0, 100.0, 160.0]  # 3 полосы

# Ограничиваем детекцию только нижней частью кадра
GLOBAL_MIN_Y = 700

# X-зоны (левая / центральная / правая)
ZONE_X = {
    0: (0, 560),
    1: (560, 1215),
    2: (1215, 1920),
}

# Фильтрация боксов
MIN_W = 50
MIN_H = 25
MAX_W = 400
MAX_H = 200
MIN_ASPECT = 0.5
MAX_ASPECT = 4.5

# Warmup для MOG2 (адаптация к освещению)
WARMUP_SECONDS = 2.0


def barrier_curve(x: float) -> float:
    """Кривая отбойника."""
    return A_BAR * (x ** 2) + B_BAR * x + C_BAR


def lane_curve(x: float, lane_idx: int) -> float:
    """Кривая триггер-линии для полосы lane_idx (0..2)."""
    return barrier_curve(x) + LANE_OFFSETS[lane_idx]


def get_lane_index(cx: float, y_max: float) -> int:
    """
    Возвращает индекс полосы (0..2), которую пересёк объект
    по самой нижней задетой кривой.
    Если не пересёк ни одну – возвращает -1.
    """
    lane_hit = -1
    for i, off in enumerate(LANE_OFFSETS):
        if y_max >= barrier_curve(cx) + off:
            lane_hit = i  # чем больше i, тем ниже линия
    return lane_hit


# ==========================
# 3. Трекер по центроидам
# ==========================

class Track:
    def __init__(self, track_id: int, bbox: Tuple[int, int, int, int], frame_idx: int):
        self.id = track_id
        self.bbox = bbox  # (x, y, w, h)
        self.first_seen = frame_idx
        self.last_frame = frame_idx
        self.hits = 0
        self.saved = False
        self.lane_id = None
        self.zone_id = None

    @property
    def center(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2, y + h / 2


class CentroidTracker:
    def __init__(self, max_distance: float = 80, max_missed: int = 20):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1

    def _dist(self, c1, c2) -> float:
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1])

    def update(self, detections: List[Tuple[int, int, int, int]], frame_idx: int) -> List[Track]:
        # сброс updated
        for t in self.tracks.values():
            t.updated = False

        # сопоставление детекций с существующими треками
        for bbox in detections:
            cx = bbox[0] + bbox[2] / 2
            cy = bbox[1] + bbox[3] / 2

            best_id = None
            best_dist = float("inf")

            for tid, tr in self.tracks.items():
                d = self._dist((cx, cy), tr.center)
                if d < best_dist and d <= self.max_distance:
                    best_dist = d
                    best_id = tid

            if best_id is not None:
                tr = self.tracks[best_id]
                tr.bbox = bbox
                tr.last_frame = frame_idx
                tr.updated = True
            else:
                tr = Track(self.next_id, bbox, frame_idx)
                tr.updated = True
                self.tracks[self.next_id] = tr
                self.next_id += 1

        # удаляем "мертвые" треки
        to_del = [tid for tid, tr in self.tracks.items()
                  if frame_idx - tr.last_frame > self.max_missed]
        for tid in to_del:
            del self.tracks[tid]

        return list(self.tracks.values())


# ==========================
# 4. AI-классификатор (ONNX, EfficientNet-B0 и др.)
# ==========================

class AIClassifier:
    """
    Классификатор на базе ONNX-модели ImageNet:
    - вход: 1x3x224x224
    - выход: 1x1000 (logits)
    Мы интерпретируем классы с ключевыми словами 'car', 'bus', 'truck',
    'motorcycle', 'scooter', 'moped', 'taxi' как 'vehicle'.
    """

    def __init__(self, model_path: Optional[Path], labels: Optional[list], conf_thresh: float = 0.55):
        self.enabled = False
        self.labels = labels
        self.thresh = conf_thresh

        if model_path is None or not model_path.exists():
            print(f"[AI] Model path invalid / not provided: {model_path}")
            return
        if self.labels is None:
            print("[AI] No ImageNet labels loaded, AI disabled.")
            return

        try:
            import onnxruntime as ort
        except ImportError:
            print("[AI] onnxruntime is not installed. Run: pip install onnxruntime")
            return

        print(f"[AI] Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.inp_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

        self.enabled = True
        print("[AI] AI enabled.")

        # ключевые слова для классов транспорта
        self.vehicle_keywords = [
            "car", "truck", "bus", "minibus", "jeep", "cab",
            "taxi", "pickup", "motorcycle", "scooter", "moped"
        ]

    def classify(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        if not self.enabled:
            return "vehicle", 1.0

        if crop_bgr is None or crop_bgr.size == 0:
            return "background", 0.0

        img = cv2.resize(crop_bgr, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None, :, :, :]  # 1x3x224x224

        out = self.session.run([self.out_name], {self.inp_name: img})[0][0]
        exp = np.exp(out - np.max(out))
        probs = exp / np.sum(exp)
        cid = int(np.argmax(probs))
        conf = float(probs[cid])
        label_name = self.labels[cid].lower()

        if any(k in label_name for k in self.vehicle_keywords):
            return "vehicle", conf
        else:
            return "background", conf

    def is_vehicle(self, crop_bgr: np.ndarray) -> bool:
        lab, conf = self.classify(crop_bgr)
        return lab == "vehicle" and conf >= self.thresh


# ==========================
# 5. Вспомогательные функции
# ==========================

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def bbox_to_xyxy(b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = b
    return x, y, x + w, y + h


def bbox_to_yolo_norm(b: Tuple[int, int, int, int], W: int, H: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = b
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2
    cy = y1 + bh / 2
    return cx / W, cy / H, bw / W, bh / H


def draw_zones_and_curves(frame: np.ndarray):
    """Отрисовать зоны (по X) и 4 дуги (отбойник + 3 линии полос)."""
    h, w = frame.shape[:2]

    # Вертикальные границы зон
    for zid, (xmin, xmax) in ZONE_X.items():
        cv2.line(frame, (xmin, GLOBAL_MIN_Y), (xmin, h), (0, 255, 255), 1)
        cv2.putText(frame, f"Z{zid}", (xmin + 5, GLOBAL_MIN_Y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Кривые: отбойник + 3 полосы (4 линии)
    for idx in range(4):
        pts = []
        for x in range(0, w, 10):
            base = barrier_curve(x)
            if idx == 0:
                y = base
            else:
                y = base + LANE_OFFSETS[idx - 1]
            pts.append((x, int(y)))
        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], (0, 0, 255) if idx > 0 else (255, 0, 0), 1)

    # Горизонтальная линия начала ROI
    cv2.line(frame, (0, GLOBAL_MIN_Y), (w, GLOBAL_MIN_Y), (255, 255, 0), 1)


# ==========================
# 6. Превью 30 секунд
# ==========================

def export_preview_30s(video: Path, out_path: Path, ai: AIClassifier):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[PREVIEW] cannot open video {video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT), fps * 30))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))
    print(f"[PREVIEW] generating 30s preview {out_path}")

    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
    warmup = int(fps * WARMUP_SECONDS)

    frame_idx = 0
    while frame_idx < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx < warmup:
            bg.apply(frame)
            frame_idx += 1
            continue

        fg = bg.apply(frame)

        # обнуляем всё, что выше интересующей зоны
        fg[:GLOBAL_MIN_Y, :] = 0

        _, fg = cv2.threshold(fg, 244, 255, cv2.THRESH_BINARY)
        fg = cv2.medianBlur(fg, 5)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dets = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < MIN_W or h < MIN_H:
                continue
            if w > MAX_W or h > MAX_H:
                continue
            y_max = y + h
            if y_max < GLOBAL_MIN_Y:
                continue
            asp = w / (h + 1e-6)
            if asp < MIN_ASPECT or asp > MAX_ASPECT:
                continue
            dets.append((x, y, w, h))

        # ближние машины первыми
        dets.sort(key=lambda b: b[1] + b[3], reverse=True)

        vis = frame.copy()
        draw_zones_and_curves(vis)

        for x, y, w, h in dets:
            cx = x + w / 2
            y_max = y + h
            lane_id = get_lane_index(cx, y_max)
            if lane_id == -1:
                continue

            x1, y1, x2, y2 = bbox_to_xyxy((x, y, w, h))
            y2 = min(H - 1, y2 + 20)
            x1 = max(0, x1)
            y1 = max(0, y1)

            crop = frame[y1:y2, x1:x2]

            if ai.enabled:
                good = ai.is_vehicle(crop)
                color = (0, 255, 0) if good else (0, 0, 255)
                lbl = f"L{lane_id} {'veh' if good else 'bg'}"
            else:
                color = (0, 255, 0)
                lbl = f"L{lane_id}"

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, lbl, (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        writer.write(vis)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[PREVIEW] saved: {out_path}")


# ==========================
# 7. Основная обработка видео
# ==========================

def process_video(
    video: Path,
    frames_dir: Path,
    labels_dir: Path,
    fps_step: int,
    illumination: int,
    weather: int,
    ai: AIClassifier,
):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[PROCESS] cannot open {video}")
        return

    name = video.stem
    video_frames_dir = frames_dir / name
    video_labels_dir = labels_dir / name
    ensure_dir(video_frames_dir)
    ensure_dir(video_labels_dir)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[PROCESS] {name}: {W}x{H} @ {fps:.2f} FPS")

    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
    warmup = int(fps * WARMUP_SECONDS)

    tracker = CentroidTracker(max_distance=80, max_missed=20)

    frame_idx = -1
    save_counter = 0

    MIN_HITS = 3
    MIN_TRACK_DUR = int(fps * 0.3)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx < warmup:
            bg.apply(frame)
            continue

        if frame_idx % fps_step != 0:
            continue

        fg = bg.apply(frame)
        fg[:GLOBAL_MIN_Y, :] = 0
        _, fg = cv2.threshold(fg, 244, 255, cv2.THRESH_BINARY)
        fg = cv2.medianBlur(fg, 5)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < MIN_W or h < MIN_H:
                continue
            if w > MAX_W or h > MAX_H:
                continue
            y_max = y + h
            if y_max < GLOBAL_MIN_Y:
                continue
            asp = w / (h + 1e-6)
            if asp < MIN_ASPECT or asp > MAX_ASPECT:
                continue
            detections.append((x, y, w, h))

        detections.sort(key=lambda b: b[1] + b[3], reverse=True)

        tracks = tracker.update(detections, frame_idx)

        for tr in tracks:
            if tr.saved:
                continue

            x, y, w, h = tr.bbox
            y_max = y + h

            # стабильность трека
            if (w >= MIN_W and h >= MIN_H and
                w <= MAX_W and h <= MAX_H and
                y_max >= GLOBAL_MIN_Y):
                tr.hits += 1
            else:
                tr.hits = 0

            if tr.hits < MIN_HITS:
                continue
            if (frame_idx - tr.first_seen) < MIN_TRACK_DUR:
                continue

            cx = x + w / 2
            lane_id = get_lane_index(cx, y_max)
            if lane_id == -1:
                continue

            # зона по X
            zone_id = None
            for zid, (xmin, xmax) in ZONE_X.items():
                if xmin <= cx <= xmax:
                    zone_id = zid
                    break
            if zone_id is None:
                continue

            # AI-проверка
            x1, y1, x2, y2 = bbox_to_xyxy((x, y, w, h))
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W - 1, x2)
            y2 = min(H - 1, y2 + 20)

            crop = frame[y1:y2, x1:x2]

            if ai.enabled and not ai.is_vehicle(crop):
                continue

            # Сохраняем РОВНО один раз
            tr.saved = True
            tr.lane_id = lane_id
            tr.zone_id = zone_id

            save_counter += 1
            idx_str = f"{save_counter:05d}"

            car_only_path = video_frames_dir / f"frame_car_only_{idx_str}.jpg"
            whole_view_path = video_frames_dir / f"frame_whole_view_{idx_str}.jpg"

            cv2.imwrite(str(car_only_path), crop)

            frame_with_box = frame.copy()
            cv2.rectangle(frame_with_box, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame_with_box,
                f"id:{tr.id} z:{zone_id} l:{lane_id}",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
            cv2.imwrite(str(whole_view_path), frame_with_box)

            bbox_xyxy = (x1, y1, x2, y2)
            cx_n, cy_n, w_n, h_n = bbox_to_yolo_norm(bbox_xyxy, W, H)
            time_sec = frame_idx / fps

            label = {
                "video_id": name,
                "frame_index": int(frame_idx),
                "frame_time_sec": float(round(time_sec, 3)),
                "image_car_only": car_only_path.name,
                "image_whole_view": whole_view_path.name,
                "zone_id": int(zone_id),   # 0/1/2 (лево/центр/право)
                "lane_id": int(lane_id),   # 0/1/2 (3 полосы по дуге)
                "illumination": int(illumination),
                "weather": int(weather),
                "bbox": {
                    "x_min": int(x1),
                    "y_min": int(y1),
                    "x_max": int(x2),
                    "y_max": int(y2),
                    "x_center_norm": cx_n,
                    "y_center_norm": cy_n,
                    "width_norm": w_n,
                    "height_norm": h_n,
                },
            }

            with open(video_labels_dir / f"frame_{idx_str}.json", "w", encoding="utf-8") as f:
                json.dump(label, f, ensure_ascii=False, indent=2)

    cap.release()
    print(f"[PROCESS] {name}: saved {save_counter} vehicles.")


# ==========================
# 8. Main
# ==========================

def main():
    parser = argparse.ArgumentParser(
        description="Детекция транспорта на 3 дугообразных полосах + AI фильтрация."
    )
    parser.add_argument("--videos_dir", type=str, default="videos")
    parser.add_argument("--frames_dir", type=str, default="frames")
    parser.add_argument("--labels_dir", type=str, default="labels")
    parser.add_argument("--fps_step", type=int, default=1)
    parser.add_argument("--illumination", type=int, default=0)
    parser.add_argument("--weather", type=int, default=0)
    parser.add_argument("--ai_model", type=str, default="effb0.onnx",
                        help="ONNX-модель классификатора (optional).")
    parser.add_argument("--ai_min_conf", type=float, default=0.55)
    parser.add_argument("--preview", action="store_true",
                        help="Если задано — создать preview_30s.mp4 для первого видео.")
    args = parser.parse_args()

    videos_dir = Path(args.videos_dir)
    frames_dir = Path(args.frames_dir)
    labels_dir = Path(args.labels_dir)
    ensure_dir(frames_dir)
    ensure_dir(labels_dir)

    video_files = sorted([p for p in videos_dir.iterdir()
                          if p.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]])
    if not video_files:
        print(f"[ERROR] No videos in {videos_dir}")
        return

    # загрузка лейблов и AI
    imagenet_labels = load_imagenet_labels(Path("imagenet_classes.txt"))
    ai = AIClassifier(Path(args.ai_model), imagenet_labels, args.ai_min_conf)

    # превью
    if args.preview:
        export_preview_30s(video_files[0], Path("preview_30s.mp4"), ai)

    # основная обработка
    for vp in video_files:
        process_video(
            vp,
            frames_dir=frames_dir,
            labels_dir=labels_dir,
            fps_step=args.fps_step,
            illumination=args.illumination,
            weather=args.weather,
            ai=ai,
        )


if __name__ == "__main__":
    main()
