"""
object_ai.py - fast, simple, single-file object recognition (made for Raspberry Pi 4B)

WHAT IT DOES
  * Detects the 80 most common everyday things out of the box (person, cup, bottle, laptop,
    phone, chair, book, dog, car ...) using a pretrained YOLOv8n model.
  * You can TEACH it extra objects on top (your keys, "my blue mug", a toy, a tool...).
    Teaching = showing the object to the camera, or giving it a folder of photos.
  * Live video: every object in the frame is found at once and returned together.

HOW IT STAYS FAST AND LAG-FREE
  * The camera is read in its own thread, so you always get the NEWEST frame (no buffer lag).
  * The neural network runs in a worker thread, the video window never waits for it.
  * Small 320x320 network input, ONNX Runtime on all 4 cores.
  * Custom objects cost almost nothing extra: they re-use the detector's own internal
    features (no second neural network).
  * Objects are tracked between frames, so labels are stable and don't flicker.

SETUP (once)
  pip install opencv-python numpy onnxruntime
  pip install onnx          <- only needed ONCE, to build the model file (see below)
  Pi ribbon camera also needs:  sudo apt install python3-picamera2

FIRST RUN
  The first call builds object_data/models/yolov8n_320.onnx (downloads ~13 MB, about 10 seconds).
  If you were given a ready-made yolov8n_320.onnx file, just put it NEXT TO object_ai.py and
  you can skip installing "onnx". Later runs start fast.
  (YOLOv8 by Ultralytics is licensed AGPL-3.0, fine for personal projects.)

TRAINING FOLDER LAYOUT (bulk training)
  my_objects/
    my mug/     1.jpg 2.jpg 3.jpg ...
    house keys/ 1.jpg 2.jpg ...

FUNCTIONS YOU CAN CALL
  import object_ai
  object_ai.load()                                      # optional warm-up at startup

  info = object_ai.detect_once()                        # look ~1.5 s, return everything seen
  info["objects"]   -> [{"label": "cup", "confidence": 0.81, "box": [x, y, w, h], ...}, ...]
  info["counts"]    -> {"person": 2, "cup": 1}
  info["sentence"]  -> "I can see 2 people and a cup."  (ready for text-to-speech)

  object_ai.find_object("house keys", timeout=5)        # -> object dict, or None if not found
  object_ai.run_detection(show=True)                    # live video, press q to quit
  object_ai.track_object("my mug", on_position=f)       # follow ONE object, f(position) every frame
  object_ai.recognize_image("photo.jpg")                # objects in a photo

  object_ai.train_object_from_camera("my mug")          # teach ONE object with the camera
  object_ai.train_from_folder("my_objects/")            # teach MANY objects from pictures
  object_ai.list_objects()                              # {"my mug": 30, ...}
  object_ai.delete_object("my mug")
"""

import os
import pickle
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# =============================================================================
# SETTINGS (the only part you normally need to change)
# =============================================================================
data_dir = Path(__file__).resolve().parent / "object_data"     # everything is saved here
model_dir = data_dir / "models"
db_file = data_dir / "objects.pkl"

input_size = 320            # network input: 256 = fastest, 320 = good balance, 416/640 = more accurate
                            # (changing it rebuilds the model automatically; needs "pip install onnx")
cpu_threads = 4             # Pi 4 has 4 cores

confidence = 0.35           # how sure the detector must be to show a normal object (0-1)
candidate_conf = 0.15       # weaker boxes that are only kept if they match a custom object
nms_iou = 0.45              # removes duplicate boxes
max_candidates = 30         # never look at more boxes than this per frame

min_votes = 2               # an object appears after being seen this many times in the last 5 frames
box_smoothing = 0.6         # 1 = boxes jump instantly, lower = smoother boxes
announce_cooldown = 10      # seconds before on_new_object() fires again for the same label

custom_threshold = 0.78     # similarity needed to call something "my mug". Higher = stricter.
custom_skip = {"person"}    # these detector classes are never checked against custom objects
hist_weight = 0.5           # how much the object's COLOR counts when matching custom objects
max_samples_per_object = 60 # more than this does not help

camera_index = 0            # 0 = first webcam. Use "picamera" to force a Pi ribbon camera.
frame_width = 640           # camera resolution (smaller = faster)
frame_height = 480
flip_camera = False         # True = mirror the camera image

min_train_object = 60       # camera training: object must be at least this many pixels wide/high
blur_min = 20               # camera training: sharpness needed
capture_gap = 0.8           # camera training: seconds between photos
same_view = 0.97            # camera training: skip photos more similar than this

image_types = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
train_variants = ((1.0, False), (1.0, True), (0.6, False), (0.35, False))   # folder training: (size, mirrored)

source_model_url = "https://github.com/Hyuto/yolov8-onnxruntime-web/raw/master/public/model/yolov8n.onnx"
model_file = model_dir / f"yolov8n_{input_size}.onnx"

train_prompts = [
    "Hold the object inside the box", "Turn it a little", "Show another side", "Tilt it a bit",
    "Move it closer", "Move it a bit back", "Turn it the other way", "Rotate it slowly",
    "Show the back", "Hold it a bit higher", "Hold it a bit lower", "One more angle please",
]

coco_names = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# =============================================================================
# INTERNAL STATE (loaded once, then reused -> fast repeated calls)
# =============================================================================
state = {"ready": False, "session": None, "input_name": None,
         "channels": [], "raw_dim": 0,
         "objects": {}, "seen": set(),                   # custom objects: name -> samples
         "context_mean": None, "context_n": 0,           # average look of "normal" scenes
         "lib_matrix": None, "lib_slices": {}}


# =============================================================================
# ONE-TIME MODEL BUILDER (you can ignore this part)
# =============================================================================
def download(url, path):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())
    if path.stat().st_size < 1_000_000:
        path.unlink()
        raise RuntimeError(f"Download from {url} looks broken.")


def build_model():
    """
    Makes yolov8n_<input_size>.onnx from a standard YOLOv8n ONNX file:
      1. resizes the network input (e.g. 640 -> 320) = much faster on a Pi
      2. exposes 3 internal feature maps, used for learning your own objects
    You can also put your own 'yolov8n_source.onnx' (80 COCO classes) in object_data/models/.
    """
    try:
        import onnx
        from onnx import helper, numpy_helper, TensorProto
    except ImportError:
        raise RuntimeError("The first run needs the 'onnx' package to build the model.\n"
                           "Run:  pip install onnx     (you can uninstall it afterwards)")
    model_dir.mkdir(parents=True, exist_ok=True)
    source = model_dir / "yolov8n_source.onnx"
    if not source.exists():
        print("[object_ai] Downloading YOLOv8n (first run only)...")
        try:
            download(source_model_url, source)
        except Exception as error:
            raise RuntimeError(f"Could not download the model: {error}\nPut a YOLOv8n ONNX file at {source} "
                               f"or a ready-made file at {model_file}")
    print("[object_ai] Building the fast model (first run only)...")
    model = onnx.load(str(source))

    def grid_total(size):                       # number of detection cells for a given input size
        return sum((size // stride) ** 2 for stride in (8, 16, 32))

    old_size = model.graph.input[0].type.tensor_type.shape.dim[2].dim_value
    if old_size != input_size:
        old_total, new_total = grid_total(old_size), grid_total(input_size)
        grid_x, grid_y, strides = [], [], []
        for stride in (8, 16, 32):
            cells = input_size // stride
            x, y = np.meshgrid(np.arange(cells) + 0.5, np.arange(cells) + 0.5)
            grid_x.append(x.flatten())
            grid_y.append(y.flatten())
            strides.append(np.full(cells * cells, stride))
        new_anchors = np.stack([np.concatenate(grid_x), np.concatenate(grid_y)])[None].astype(np.float32)
        new_strides = np.concatenate(strides)[None].astype(np.float32)

        for node in model.graph.node:           # fix every constant that depends on the input size
            if node.op_type != "Constant":
                continue
            old = numpy_helper.to_array(node.attribute[0].t)
            if old.shape == (1, 2, old_total):
                new = new_anchors
            elif old.shape == (1, old_total):
                new = new_strides
            elif old.ndim == 1 and old.dtype == np.int64 and old.size > 0 and old[-1] == old_total:
                new = old.copy()
                new[-1] = new_total
            else:
                continue
            node.attribute[0].t.CopyFrom(numpy_helper.from_array(new, node.name))

        for info, shape in ((model.graph.input[0], [1, 3, input_size, input_size]),
                            (model.graph.output[0], [1, 84, new_total])):
            del info.type.tensor_type.shape.dim[:]
            for size in shape:
                info.type.tensor_type.shape.dim.add().dim_value = size

    existing = {name for node in model.graph.node for name in node.output}
    for tensor in ("/model.15/cv2/act/Mul_output_0", "/model.18/cv2/act/Mul_output_0",
                   "/model.21/cv2/act/Mul_output_0"):
        if tensor not in existing:
            raise RuntimeError("This ONNX file is not a standard YOLOv8n export. Delete it and run again "
                               "to download the default one.")
        model.graph.output.append(helper.make_tensor_value_info(tensor, TensorProto.FLOAT, None))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, str(model_file))
    print(f"[object_ai] Model ready: {model_file}")


# =============================================================================
# LOADING
# =============================================================================
def load():
    """Load model + saved objects. Called automatically, but call it at startup to warm up."""
    if state["ready"]:
        return
    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError("Please run:  pip install onnxruntime")
    beside_script = Path(__file__).resolve().parent / model_file.name      # ready-made file next to this script?
    if model_file.exists():
        model_path = model_file
    elif beside_script.exists():
        model_path = beside_script
    else:
        build_model()
        model_path = model_file

    options = ort.SessionOptions()
    options.intra_op_num_threads = cpu_threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    state["session"] = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    state["input_name"] = state["session"].get_inputs()[0].name
    if len(state["session"].get_outputs()) != 4:
        raise RuntimeError(f"{model_path} has no feature outputs. Delete it and run again to rebuild it.")

    # warm-up run (the first run is always slow), also tells us the feature sizes
    dummy = np.zeros((1, 3, input_size, input_size), np.float32)
    outputs = state["session"].run(None, {state["input_name"]: dummy})
    state["channels"] = [fmap.shape[1] for fmap in outputs[1:]]
    state["raw_dim"] = sum(state["channels"])

    state["context_mean"] = np.zeros(state["raw_dim"], np.float32)
    if db_file.exists():
        with open(db_file, "rb") as file:
            data = pickle.load(file)
        state["objects"], state["seen"] = data["objects"], data["seen"]
        state["context_mean"], state["context_n"] = data["context_mean"], data["context_n"]
    rebuild_library()
    state["ready"] = True


# =============================================================================
# CUSTOM OBJECT LIBRARY
# =============================================================================
def color_histogram(frame, box):
    """A tiny summary of the object's colors (32 numbers)."""
    x, y, w, h = box
    crop = frame[max(0, y):max(0, y) + max(h, 1), max(0, x):max(0, x) + max(w, 1)]
    if crop.size == 0:
        return np.zeros(32, np.float32)
    hsv = cv2.cvtColor(cv2.resize(crop, (32, 32)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    return (hist / (np.linalg.norm(hist) + 1e-9)).astype(np.float32)


def raw_features(maps, lbox):
    """Average the detector's internal features inside a box (no extra neural network needed!)."""
    x1, y1, x2, y2 = lbox
    parts = []
    for fmap in maps:
        height, width = fmap.shape[2], fmap.shape[3]
        scale = width / input_size
        left = min(max(int(x1 * scale), 0), width - 1)
        top = min(max(int(y1 * scale), 0), height - 1)
        right = min(max(int(np.ceil(x2 * scale)), left + 1), width)
        bottom = min(max(int(np.ceil(y2 * scale)), top + 1), height)
        parts.append(fmap[0, :, top:bottom, left:right].mean(axis=(1, 2)))
    return np.concatenate(parts)


def to_embedding(raw, hist):
    """Raw features + color -> a clean unit-length fingerprint. Works on one row or many rows."""
    raw = np.atleast_2d(raw) - state["context_mean"]        # remove what every scene has in common
    hist = np.atleast_2d(hist)
    parts, start = [], 0
    for size in state["channels"]:
        part = raw[:, start:start + size]
        parts.append(part / (np.linalg.norm(part, axis=1, keepdims=True) + 1e-9))
        start += size
    features = np.hstack(parts)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    fingerprint = np.hstack([features, hist_weight * hist])
    return fingerprint / np.linalg.norm(fingerprint, axis=1, keepdims=True)


def rebuild_library():
    """Stack all custom fingerprints in one matrix so matching is a single multiplication."""
    arrays, slices, position = [], {}, 0
    for name in sorted(state["objects"]):
        data = state["objects"][name]
        arrays.append(to_embedding(data[:, :state["raw_dim"]], data[:, state["raw_dim"]:]))
        slices[name] = (position, position + len(data))
        position += len(data)
    state["lib_matrix"] = np.vstack(arrays).astype(np.float32) if arrays else np.zeros((0, 1), np.float32)
    state["lib_slices"] = slices


def save_database():
    data_dir.mkdir(parents=True, exist_ok=True)
    temp_file = db_file.with_suffix(".tmp")
    with open(temp_file, "wb") as file:
        pickle.dump({"objects": state["objects"], "seen": state["seen"],
                     "context_mean": state["context_mean"], "context_n": state["context_n"]}, file)
    os.replace(temp_file, db_file)          # safe save, never leaves a half-written file
    rebuild_library()


def update_context(maps):
    """Learn what an average scene looks like (used to make custom matching sharper)."""
    vector = np.concatenate([fmap[0].mean(axis=(1, 2)) for fmap in maps]).astype(np.float32)
    state["context_n"] = min(state["context_n"] + 1, 1000)
    state["context_mean"] = state["context_mean"] + (vector - state["context_mean"]) / state["context_n"]


def add_samples(name, rows):
    new_array = np.vstack(rows).astype(np.float32)
    if name in state["objects"]:
        new_array = np.vstack([state["objects"][name], new_array])
    if len(new_array) > max_samples_per_object:             # keep an evenly spread subset
        keep = np.linspace(0, len(new_array) - 1, max_samples_per_object).astype(int)
        new_array = new_array[keep]
    state["objects"][name] = new_array


# =============================================================================
# CORE: run the network, find boxes, match custom objects
# =============================================================================
def detect(frame, min_conf=candidate_conf):
    """
    Run the neural network ONCE on a frame.
    Returns (candidates, feature_maps, (scale, pad_x, pad_y)).
    Each candidate: {"label", "class_id", "score", "box": [x, y, w, h], "lbox": box inside the network image}
    """
    frame_h, frame_w = frame.shape[:2]
    scale = min(input_size / frame_w, input_size / frame_h)
    new_w, new_h = int(round(frame_w * scale)), int(round(frame_h * scale))
    pad_x, pad_y = (input_size - new_w) // 2, (input_size - new_h) // 2
    canvas = np.full((input_size, input_size, 3), 114, np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h))
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (input_size, input_size), swapRB=True)
    outputs = state["session"].run(None, {state["input_name"]: blob})
    maps = outputs[1:]
    info = (scale, pad_x, pad_y)

    predictions = outputs[0][0].T                           # one row per cell: cx, cy, w, h, 80 scores
    scores = predictions[:, 4:]
    class_ids = scores.argmax(1)
    best = scores.max(1)
    keep = best >= min_conf
    predictions, class_ids, best = predictions[keep], class_ids[keep], best[keep]
    if len(best) == 0:
        return [], maps, info

    cx, cy, bw, bh = predictions[:, :4].T
    x1, y1 = cx - bw / 2, cy - bh / 2
    nms_boxes = np.stack([x1 + class_ids * 1000, y1, bw, bh], 1).tolist()     # +class*1000 = per-class NMS
    kept = np.array(cv2.dnn.NMSBoxes(nms_boxes, best.tolist(), min_conf, nms_iou)).flatten()[:max_candidates]

    candidates = []
    for i in kept:
        left = int(max((x1[i] - pad_x) / scale, 0))
        top = int(max((y1[i] - pad_y) / scale, 0))
        right = int(min((x1[i] + bw[i] - pad_x) / scale, frame_w))
        bottom = int(min((y1[i] + bh[i] - pad_y) / scale, frame_h))
        if right - left < 4 or bottom - top < 4:
            continue
        candidates.append({"label": coco_names[class_ids[i]], "class_id": int(class_ids[i]),
                           "score": float(best[i]), "box": [left, top, right - left, bottom - top],
                           "lbox": (float(x1[i]), float(y1[i]), float(x1[i] + bw[i]), float(y1[i] + bh[i]))})
    return candidates, maps, info


def to_network_box(box, info):
    """Frame box [x, y, w, h] -> box inside the network image (x1, y1, x2, y2)."""
    scale, pad_x, pad_y = info
    x, y, w, h = box
    return (x * scale + pad_x, y * scale + pad_y, (x + w) * scale + pad_x, (y + h) * scale + pad_y)


def box_overlap(box_a, box_b):
    """How much two boxes [x, y, w, h] overlap, from 0 to 1."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    inside = width * height
    total = aw * ah + bw * bh - inside
    return inside / total if total > 0 else 0


def match_custom_objects(frame, maps, candidates):
    """Check every candidate box against the objects YOU taught. Adds 'custom' and 'custom_score'."""
    for candidate in candidates:
        candidate["custom"], candidate["custom_score"] = None, 0.0
    if len(state["lib_matrix"]) == 0:
        return
    usable = [c for c in candidates if c["label"] not in custom_skip]
    if not usable:
        return
    fingerprints = np.vstack([to_embedding(raw_features(maps, c["lbox"]), color_histogram(frame, c["box"]))
                              for c in usable])
    similarities = fingerprints @ state["lib_matrix"].T
    for candidate, row in zip(usable, similarities):
        for name, (start, end) in state["lib_slices"].items():
            score = float(row[start:end].max())
            if score > candidate["custom_score"]:
                candidate["custom_score"] = score
                if score >= custom_threshold:
                    candidate["custom"] = name

    # the same object can be boxed twice (e.g. as "cup" and "bowl"): keep only the best box
    matched = sorted([c for c in usable if c["custom"]], key=lambda c: -c["custom_score"])
    kept = []
    for candidate in matched:
        if any(k["custom"] == candidate["custom"] and box_overlap(k["box"], candidate["box"]) > 0.5 for k in kept):
            candidate["custom"] = None
        else:
            kept.append(candidate)


# =============================================================================
# TRACKER (keeps labels stable between frames, smooths boxes)
# =============================================================================
class Track:
    """One object being followed."""

    def __init__(self, track_id, candidate):
        self.id = track_id
        self.box = [float(v) for v in candidate["box"]]
        self.votes = deque(maxlen=5)            # last guesses: (label, score, is_custom, base_label) or None
        self.votes.append(candidate["vote"])
        self.missed = 0

    def add(self, candidate):
        if candidate["vote"] is None:
            self.miss()
            return
        self.box = [old * (1 - box_smoothing) + new * box_smoothing for old, new in zip(self.box, candidate["box"])]
        self.votes.append(candidate["vote"])
        self.missed = 0

    def miss(self):
        self.votes.append(None)
        self.missed += 1

    def result(self, needed_votes):
        """The final answer for this object, or None if we are not sure yet."""
        real = [vote for vote in self.votes if vote is not None]
        if self.missed > 2 or len(real) < needed_votes:
            return None
        labels = [vote[0] for vote in real]
        label = max(set(labels), key=labels.count)
        if labels.count(label) < needed_votes:
            return None
        matching = [vote for vote in real if vote[0] == label]
        return {"id": self.id, "label": label,
                "confidence": round(sum(vote[1] for vote in matching) / len(matching), 2),
                "box": [int(v) for v in self.box],
                "custom": matching[-1][2], "base_label": matching[-1][3]}


class Tracker:
    def __init__(self, only=None, needed_votes=None):
        self.tracks = []
        self.next_id = 1
        self.only = {label.lower() for label in only} if only else None
        self.needed_votes = needed_votes or min_votes

    def make_vote(self, candidate):
        if candidate["custom"]:
            return (candidate["custom"], candidate["custom_score"], True, candidate["label"])
        if candidate["score"] >= confidence and (self.only is None or candidate["label"] in self.only):
            return (candidate["label"], candidate["score"], False, candidate["label"])
        return None

    def update(self, frame):
        """Look at a new frame. Returns the list of objects visible right now."""
        candidates, maps, _ = detect(frame)
        match_custom_objects(frame, maps, candidates)
        for candidate in candidates:
            candidate["vote"] = self.make_vote(candidate)

        # connect candidates to existing tracks (biggest overlap first)
        pairs = []
        for ci, candidate in enumerate(candidates):
            for ti, track in enumerate(self.tracks):
                overlap = box_overlap(candidate["box"], track.box)
                if overlap > 0.3:
                    pairs.append((overlap, ci, ti))
        pairs.sort(reverse=True)
        used_candidates, used_tracks = set(), set()
        for _, ci, ti in pairs:
            if ci in used_candidates or ti in used_tracks:
                continue
            used_candidates.add(ci)
            used_tracks.add(ti)
            self.tracks[ti].add(candidates[ci])
        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.miss()
        for ci, candidate in enumerate(candidates):
            if ci not in used_candidates and candidate["vote"] is not None:
                self.tracks.append(Track(self.next_id, candidate))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.missed <= 6]
        results = [t.result(self.needed_votes) for t in self.tracks]
        return [r for r in results if r is not None]


class Follower:
    """Locks onto ONE object by name and keeps following that same object."""

    def __init__(self, name, lost_seconds=1.0):
        self.name = name.lower()
        self.lost_seconds = lost_seconds        # how long we wait for the object to come back
        self.locked_id = None
        self.last_box = None
        self.last_seen = 0.0

    def update(self, objects, frame_shape):
        """Returns the followed object's position dict, or None if it is not visible right now."""
        matches = [obj for obj in objects if obj["label"].lower() == self.name]
        chosen = None
        if self.locked_id is not None:
            chosen = next((obj for obj in matches if obj["id"] == self.locked_id), None)
            if chosen is None:                  # same object but the tracker gave it a new id?
                near = [obj for obj in matches if box_overlap(obj["box"], self.last_box) > 0.3]
                if near:
                    chosen = max(near, key=lambda obj: box_overlap(obj["box"], self.last_box))
            if chosen is None and time.time() - self.last_seen > self.lost_seconds:
                self.locked_id = None           # gone for too long: lock onto the next one we see
        if chosen is None and self.locked_id is None and matches:
            chosen = max(matches, key=lambda obj: obj["box"][2] * obj["box"][3] * obj["confidence"])
        if chosen is None:
            return None

        self.locked_id, self.last_box, self.last_seen = chosen["id"], chosen["box"], time.time()
        frame_h, frame_w = frame_shape[:2]
        x, y, w, h = chosen["box"]
        center_x, center_y = x + w / 2, y + h / 2
        return {"id": chosen["id"], "label": chosen["label"], "confidence": chosen["confidence"],
                "box": chosen["box"], "center": [int(center_x), int(center_y)],
                "offset": [round((center_x - frame_w / 2) / (frame_w / 2), 2),      # -1 = far left, +1 = far right
                           round((center_y - frame_h / 2) / (frame_h / 2), 2)],     # -1 = top, +1 = bottom
                "size": round(w * h / (frame_w * frame_h), 3),                      # 0.1 = fills 10% of the picture
                "frame_size": [frame_w, frame_h]}


# =============================================================================
# CAMERA (reads in its own thread -> you always get the newest frame, no lag)
# =============================================================================
class Camera:
    def __init__(self):
        self.webcam = None
        self.picam = None
        if camera_index != "picamera":
            if sys.platform.startswith("linux"):
                backend = cv2.CAP_V4L2                  # Raspberry Pi / Linux
            elif sys.platform == "win32":
                backend = cv2.CAP_DSHOW                 # Windows
            else:
                backend = cv2.CAP_ANY
            webcam = cv2.VideoCapture(camera_index, backend)
            if not webcam.isOpened():
                webcam.release()
                webcam = cv2.VideoCapture(camera_index)
            if webcam.isOpened():
                webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                webcam.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
                webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
                webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if webcam.read()[0]:
                    self.webcam = webcam
                else:
                    webcam.release()

        if self.webcam is None:                         # fall back to the Pi ribbon camera
            try:
                from picamera2 import Picamera2
                self.picam = Picamera2()
                self.picam.configure(self.picam.create_preview_configuration(
                    main={"size": (frame_width, frame_height), "format": "RGB888"}))
                self.picam.start()
            except Exception as error:
                raise RuntimeError("No camera could be opened. Check it is plugged in and not used by "
                                   f"another app, or try camera_index = 1. (Ribbon camera error: {error})")

        self.frame = None
        self.frame_id = 0
        self.running = True
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self.keep_reading, daemon=True)
        self.thread.start()

    def grab(self):
        if self.webcam is not None:
            ok, frame = self.webcam.read()
            return frame if ok else None
        return self.picam.capture_array()               # "RGB888" gives OpenCV's BGR order

    def keep_reading(self):
        while self.running:
            frame = self.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            if flip_camera:
                frame = cv2.flip(frame, 1)
            with self.condition:
                self.frame = frame
                self.frame_id += 1
                self.condition.notify_all()

    def get(self, last_id=0, timeout=1.0):
        """Wait for a frame newer than last_id. Returns (frame, frame_id)."""
        with self.condition:
            self.condition.wait_for(lambda: self.frame_id > last_id or not self.running, timeout)
            return self.frame, self.frame_id

    def release(self):
        self.running = False
        self.thread.join(timeout=2)
        if self.webcam is not None:
            self.webcam.release()
        if self.picam is not None:
            self.picam.stop()
            self.picam.close()


# =============================================================================
# SMALL HELPERS: counting, sentences, drawing
# =============================================================================
irregular_plurals = {"person": "people", "knife": "knives", "sheep": "sheep", "scissors": "scissors",
                     "skis": "skis", "mouse": "mice", "broccoli": "broccoli"}


def plural(label):
    if label in irregular_plurals:
        return irregular_plurals[label]
    if label.endswith(("s", "x", "ch", "sh")):
        return label + "es"
    return label + "s"


def count_objects(objects):
    """[{'label': 'cup'}, {'label': 'cup'}] -> {'cup': 2}"""
    counts = {}
    for obj in objects:
        counts[obj["label"]] = counts.get(obj["label"], 0) + 1
    return counts


def make_sentence(objects):
    """Objects -> 'I can see 2 people and a cup.' (custom objects keep the name you gave them)"""
    counts = count_objects(objects)
    custom_names = {obj["label"] for obj in objects if obj["custom"]}
    if not counts:
        return "I can't see any objects."
    phrases = []
    for label, number in counts.items():
        if label in custom_names:
            phrases.append(label if number == 1 else f"{label} ({number} of them)")
        elif number == 1:
            phrases.append(("an " if label[0] in "aeiou" else "a ") + label)
        else:
            phrases.append(f"{number} {plural(label)}")
    if len(phrases) == 1:
        return f"I can see {phrases[0]}."
    return "I can see " + ", ".join(phrases[:-1]) + " and " + phrases[-1] + "."


def draw_objects(frame, objects):
    for obj in objects:
        x, y, w, h = obj["box"]
        seed = sum(ord(letter) for letter in obj["label"])
        color = ((seed * 37) % 200 + 55, (seed * 91) % 200 + 55, (seed * 53) % 200 + 55)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3 if obj["custom"] else 2)
        text = f"{'* ' if obj['custom'] else ''}{obj['label']} {obj['confidence']:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y, text_h + 8)
        cv2.rectangle(frame, (x, top - text_h - 8), (x + text_w + 6, top), color, -1)
        cv2.putText(frame, text, (x + 3, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)


def shrink(image, max_side):
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    return cv2.resize(image, (int(width * scale), int(height * scale))) if scale < 1 else image


reported_errors = set()


def safe_call(function, *args):
    """Run your callback; a mistake in it must not stop the detection (the error is shown once)."""
    try:
        function(*args)
    except Exception as error:
        if function not in reported_errors:
            reported_errors.add(function)
            print(f"[object_ai] Error in your callback {function.__name__}: {error}")


# =============================================================================
# 1) LIVE VIDEO DETECTION
# =============================================================================
def run_detection(show=True, on_update=None, on_new_object=None, duration=None, stop_event=None, only=None,
                  follow=None, on_position=None):
    """
    Watch the camera and find ALL objects in every frame.
      show           True = show a window (press q to quit). False = no screen needed.
      on_update      function(objects) called after every processed frame with ALL visible objects
      on_new_object  function(label, confidence) called when a new object appears (10 s cooldown per label)
      duration       stop after this many seconds (None = run until stopped)
      stop_event     a threading.Event; call .set() on it to stop from another thread
      only           e.g. ["person", "cup"] = report only these normal objects (your custom ones always show)
      follow         name of ONE object to follow, e.g. "my mug". Only that object is drawn and reported.
      on_position    function(position) called every frame while following. position is a dict with
                     "center", "offset", "size", "box" ... or None when the object is not visible.
                     (see track_object() below, which is the easy way to use this)
    Returns {label: highest number seen at once}.
    """
    load()
    camera = Camera()
    tracker = Tracker(only)
    follower = Follower(follow) if follow else None
    shared = {"objects": [], "ms": 0.0, "stop": False, "error": None, "position": None}
    most_seen, announced, known_ids = {}, {}, set()

    def worker():                               # runs the neural network, never blocks the video
        last_id = 0
        try:
            while not shared["stop"]:
                frame, frame_id = camera.get(last_id)
                if frame is None or frame_id == last_id:
                    continue
                last_id = frame_id
                started = time.time()
                objects = tracker.update(frame)
                if follower:                    # keep only the one object we are following
                    position = follower.update(objects, frame.shape)
                    objects = [obj for obj in objects if position and obj["id"] == position["id"]]
                    shared["position"] = position
                    if on_position:
                        safe_call(on_position, position)
                shared["ms"] = 0.8 * shared["ms"] + 0.2 * (time.time() - started) * 1000
                shared["objects"] = objects
                for label, number in count_objects(objects).items():
                    most_seen[label] = max(most_seen.get(label, 0), number)
                for obj in objects:
                    if obj["id"] not in known_ids:
                        known_ids.add(obj["id"])
                        if on_new_object and time.time() - announced.get(obj["label"], 0) > announce_cooldown:
                            announced[obj["label"]] = time.time()
                            safe_call(on_new_object, obj["label"], obj["confidence"])
                if on_update:
                    safe_call(on_update, objects)
        except Exception as error:
            shared["error"] = error

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    start_time, last_id = time.time(), 0
    try:
        while shared["error"] is None:
            if stop_event is not None and stop_event.is_set():
                break
            if duration is not None and time.time() - start_time > duration:
                break
            if not show:
                time.sleep(0.05)
                continue
            frame, frame_id = camera.get(last_id)
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id
            view = frame.copy()
            draw_objects(view, shared["objects"])
            summary = ", ".join(f"{label} x{number}" for label, number in count_objects(shared["objects"]).items())
            if follower:
                position = shared["position"]
                height, width = view.shape[:2]
                cv2.drawMarker(view, (width // 2, height // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
                if shared["objects"] and position:
                    cv2.line(view, (width // 2, height // 2), tuple(position["center"]), (0, 255, 255), 1)
                    summary = f"following {follow}: x={position['offset'][0]:+.2f} y={position['offset'][1]:+.2f}"
                else:
                    summary = f"searching for {follow}..."
            cv2.putText(view, f"{shared['ms']:.0f} ms/detect  {summary}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Object Detection (q = quit)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        shared["stop"] = True
        thread.join(timeout=3)
        camera.release()
        if show:
            cv2.destroyAllWindows()
    if shared["error"] is not None:
        raise shared["error"]
    return most_seen


def track_object(name, on_position=None, show=True, duration=None, stop_event=None):
    """
    Follow ONE object by name (a normal one like "cup" or one you taught like "my mug").
    It waits until the object is visible, locks onto it and reports its position every frame.
      on_position  function(position). position = {"center": [x, y], "offset": [dx, dy], "size": 0.12,
                   "box": [x, y, w, h], "confidence": 0.9, ...}  or None when the object is not visible.
                   offset: dx -1 (far left) .. +1 (far right), dy -1 (top) .. +1 (bottom), 0,0 = centered.
                   Perfect for steering a servo / robot / pan-tilt camera towards the object.
      show         True = window (press q to quit). False = no screen needed.
      duration     stop after this many seconds (None = run until stopped)
      stop_event   a threading.Event; call .set() on it to stop from another thread
    Returns the last position seen (or None).
    """
    last = {"position": None}

    def remember(position):
        if position:
            last["position"] = position
        if on_position:
            on_position(position)

    run_detection(show=show, duration=duration, stop_event=stop_event, follow=name, on_position=remember)
    return last["position"]


def detect_once(duration=1.5, only=None):
    """
    Look through the camera for about `duration` seconds and return everything seen, together.
    Returns {"objects": [...], "counts": {"person": 2}, "sentence": "I can see 2 people."}
    """
    load()
    camera = Camera()
    tracker = Tracker(only)
    start_time, last_id, frames, objects = time.time(), 0, 0, []
    try:
        while True:
            elapsed = time.time() - start_time
            if elapsed > duration + 3 or (elapsed > duration and frames > min_votes):
                break
            frame, frame_id = camera.get(last_id)
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id
            objects = tracker.update(frame)
            frames += 1
    finally:
        camera.release()
    counts = count_objects(objects)
    return {"objects": objects, "counts": counts, "sentence": make_sentence(objects)}


def find_object(name, timeout=5):
    """Look for a specific object (normal or custom). Returns its info dict, or None if not found."""
    load()
    camera = Camera()
    tracker = Tracker()
    start_time, last_id = time.time(), 0
    try:
        while time.time() - start_time < timeout:
            frame, frame_id = camera.get(last_id)
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id
            for obj in tracker.update(frame):
                if obj["label"].lower() == name.lower():
                    return obj
        return None
    finally:
        camera.release()


def recognize_image(path, only=None):
    """Find all objects in a photo. Returns the same kind of list as detect_once()['objects']."""
    load()
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return Tracker(only, needed_votes=1).update(shrink(image, 1280))


# =============================================================================
# 2) TEACH ONE OBJECT WITH THE CAMERA
# =============================================================================
def pick_training_box(frame, candidates, info):
    """Which part of the picture is the object? Use the detector's box if it found one, else a center box."""
    frame_h, frame_w = frame.shape[:2]
    best = None
    for c in candidates:
        x, y, w, h = c["box"]
        center_x, center_y = x + w / 2, y + h / 2
        area = w * h / (frame_w * frame_h)
        if (c["label"] != "person" and abs(center_x - frame_w / 2) < 0.3 * frame_w
                and abs(center_y - frame_h / 2) < 0.3 * frame_h and 0.02 < area < 0.8):
            if best is None or c["score"] > best["score"]:
                best = c
    if best is not None:
        return best["box"], best["lbox"], "detector"
    side = int(0.5 * min(frame_w, frame_h))
    box = [(frame_w - side) // 2, (frame_h - side) // 2, side, side]
    return box, to_network_box(box, info), "guide"


def check_object_quality(frame, box):
    x, y, w, h = box
    if w < min_train_object or h < min_train_object:
        return False, "Move the object closer"
    gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (96, 96))
    if gray.mean() < 40:
        return False, "Too dark - add light"
    if cv2.Laplacian(gray, cv2.CV_64F).var() < blur_min:
        return False, "Hold still (blurry)"
    return True, ""


def square_picture(frame, box, size):
    """Cut the box out and pad it to a square so thumbnails don't look stretched."""
    x, y, w, h = box
    crop = frame[y:y + h, x:x + w]
    scale = size / max(w, h)
    crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((size, size, 3), 30, np.uint8)
    top, left = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    canvas[top:top + crop.shape[0], left:left + crop.shape[1]] = crop
    return canvas


def make_side_panel(height, live_picture, saved_pictures, total):
    """Right-hand panel: live object next to the last saved one, thumbnails, progress bar."""
    panel_width = 300
    panel = np.full((height, panel_width, 3), 30, np.uint8)

    def paste(image, x, y, size):
        panel[y:y + size, x:x + size] = cv2.resize(image, (size, size))

    cv2.putText(panel, "LIVE", (45, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(panel, "LAST SAVED", (170, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    if live_picture is not None:
        paste(live_picture, 10, 30, 130)
    if saved_pictures:
        paste(saved_pictures[-1], 160, 30, 130)
    for index, picture in enumerate(saved_pictures):
        row, column = divmod(index, 4)
        y = 185 + row * 72
        if y + 66 > height - 40:
            break
        paste(picture, 10 + column * 72, y, 66)
    progress = len(saved_pictures) / max(total, 1)
    cv2.rectangle(panel, (10, height - 30), (panel_width - 10, height - 12), (80, 80, 80), 1)
    cv2.rectangle(panel, (10, height - 30), (10 + int((panel_width - 20) * progress), height - 12), (0, 200, 0), -1)
    cv2.putText(panel, f"{len(saved_pictures)}/{total}", (panel_width // 2 - 20, height - 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return panel


def train_object_from_camera(name, samples=15, show=True, on_prompt=None, timeout=120, replace=False):
    """
    Teach ONE object using the camera. Hold it in the middle of the picture; photos are taken
    automatically while it tells you how to turn it. Only sharp, different-looking shots are kept.
      name       what to call the object, e.g. "my mug"
      samples    how many photos to take
      show       True = window with live view and saved shots side by side. False = no screen.
      on_prompt  function(text) called with each instruction (connect your text-to-speech here)
      timeout    give up after this many seconds
      replace    True = forget the old data of this object first
    Returns how many photos were saved.
    """
    load()
    name = name.strip()
    if not name:
        raise ValueError("Please give a name.")

    camera = Camera()
    rows, kept, saved_pictures = [], [], []
    start_time, last_photo_time, last_id = time.time(), 0.0, 0
    last_prompt, stopped_early = None, False

    def say(text):
        print(f"[object_ai] {text}")
        if on_prompt:
            on_prompt(text)

    say(f"Learning '{name}'. I will take {samples} photos.")
    try:
        while len(saved_pictures) < samples and time.time() - start_time < timeout:
            frame, frame_id = camera.get(last_id)
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id

            prompt = train_prompts[len(saved_pictures) % len(train_prompts)]
            if prompt != last_prompt:
                say(prompt)
                last_prompt = prompt

            candidates, maps, info = detect(frame)
            update_context(maps)
            box, lbox, source = pick_training_box(frame, candidates, info)
            status = prompt
            live_picture = square_picture(frame, box, 130)

            ok, advice = check_object_quality(frame, box)
            if not ok:
                status = advice
            elif time.time() - last_photo_time >= capture_gap:
                raw = np.concatenate([raw_features(maps, lbox), color_histogram(frame, box)])
                fingerprint = to_embedding(raw[:state["raw_dim"]], raw[state["raw_dim"]:])[0]
                stuck = time.time() - last_photo_time > 6           # relax the variety rule if stuck
                too_similar = kept and max(float(np.dot(k, fingerprint)) for k in kept) > same_view
                if too_similar and not stuck:
                    status = "Change the angle a little"
                else:
                    kept.append(fingerprint)
                    rows.append(raw)
                    saved_pictures.append(live_picture.copy())
                    last_photo_time = time.time()
                    print(f"[object_ai] saved photo {len(saved_pictures)}/{samples}")

            if show:
                view = frame.copy()
                x, y, w, h = box
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 220, 0) if source == "detector" else (0, 220, 255), 2)
                cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(view, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                panel = make_side_panel(view.shape[0], live_picture, saved_pictures, samples)
                cv2.imshow(f"Teaching: {name} (q = stop)", np.hstack([view, panel]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stopped_early = True
                    break
    finally:
        camera.release()
        if show:
            cv2.destroyAllWindows()

    if len(saved_pictures) < 3:
        say("Not enough good photos, nothing saved. Try better light and hold the object in the middle.")
        return 0
    if replace:
        state["objects"].pop(name, None)
    add_samples(name, rows)
    save_database()
    say(f"Saved {len(saved_pictures)} photos of {name}." + (" (stopped early)" if stopped_early else ""))
    return len(saved_pictures)


# =============================================================================
# 3) BULK TRAINING FROM A FOLDER
# =============================================================================
def name_from_filename(path):
    """key_2.jpg -> key"""
    text = path.stem
    return text.rstrip("0123456789").rstrip("_- ") or text


def train_from_folder(folder, force=False, verbose=True):
    """
    Teach many objects from pictures: folder/ObjectName/picture.jpg
    The object should be the main thing in each picture.
      force=False  only NEW pictures are processed (re-running is fast)
      force=True   forget these objects and learn them again from scratch
    Returns a summary dictionary.
    """
    load()
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    pictures = []                                  # (object name, picture path)
    for item in sorted(folder.iterdir()):
        if item.is_dir():
            pictures += [(item.name, f) for f in sorted(item.rglob("*")) if f.suffix.lower() in image_types]
        elif item.suffix.lower() in image_types:
            pictures.append((name_from_filename(item), item))

    if force:
        for name in {name for name, _ in pictures}:
            state["objects"].pop(name, None)

    new_rows = {}
    skipped, unreadable = 0, []
    for name, path in pictures:
        key = f"{path.resolve()}|{path.stat().st_size}|{int(path.stat().st_mtime)}"
        if not force and key in state["seen"]:
            skipped += 1
            continue
        state["seen"].add(key)
        image = cv2.imread(str(path))
        if image is None:
            unreadable.append(str(path))
            continue
        image = shrink(image, 1280)
        image_h, image_w = image.shape[:2]

        # 1) where is the object? use the detector's biggest box, or the whole picture
        candidates, first_maps, first_info = detect(image)
        update_context(first_maps)
        big = [c for c in candidates if c["label"] != "person" and c["box"][2] * c["box"][3] > 0.15 * image_w * image_h]
        if big:
            box = max(big, key=lambda c: c["box"][2] * c["box"][3])["box"]
        else:                                      # nothing found: assume the object fills the picture
            box = [0, 0, image_w, image_h]

        # 2) learn it normal, mirrored and smaller (objects look smaller when they are far from the camera)
        for scale_factor, mirrored in train_variants:
            view, view_box = image, list(box)
            if mirrored:
                view = cv2.flip(view, 1)
                view_box[0] = image_w - box[0] - box[2]
            if scale_factor < 1:
                small = cv2.resize(view, None, fx=scale_factor, fy=scale_factor)
                left, top = (image_w - small.shape[1]) // 2, (image_h - small.shape[0]) // 2
                view = np.full_like(image, 114)
                view[top:top + small.shape[0], left:left + small.shape[1]] = small
                view_box = [int(left + view_box[0] * scale_factor), int(top + view_box[1] * scale_factor),
                            int(view_box[2] * scale_factor), int(view_box[3] * scale_factor)]
            if scale_factor == 1 and not mirrored:
                maps, info = first_maps, first_info
            else:
                _, maps, info = detect(view)
            new_rows.setdefault(name, []).append(
                np.concatenate([raw_features(maps, to_network_box(view_box, info)), color_histogram(view, view_box)]))
        if verbose:
            print(f"  [ok] {name}: {path.name}")

    for name, rows in new_rows.items():
        add_samples(name, rows)
    save_database()

    summary = {"objects_updated": sorted(new_rows),
               "images_used": sum(len(rows) // len(train_variants) for rows in new_rows.values()),
               "skipped_already_trained": skipped, "unreadable": unreadable}
    if verbose:
        print(f"[object_ai] Done: {summary['images_used']} new images, {skipped} skipped.")
    return summary


# =============================================================================
# SMALL HELPERS
# =============================================================================
def list_objects():
    """Returns {custom object name: number of samples}."""
    load()
    return {name: len(array) for name, array in sorted(state["objects"].items())}


def delete_object(name):
    """Forget a custom object. Returns True if it existed."""
    load()
    if name not in state["objects"]:
        return False
    del state["objects"][name]
    save_database()
    return True
