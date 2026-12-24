"""

HOW IT WORKS
  1. YuNet finds faces in a picture (tiny + fast).
  2. SFace turns each face into 128 numbers ("embedding"). Same person = similar numbers.
  3. Known people's numbers are saved in face_data/faces.pkl.
  4. To recognize someone we compare their numbers with the saved ones.
  The two models (~40 MB) download automatically on the first run. After that it works offline.

SETUP
  pip install opencv-python numpy        (OpenCV 4.8 or newer)
  Ribbon camera on the Pi also needs:    sudo apt install python3-picamera2

BULK TRAINING FOLDER LAYOUT
  people/
    Alice/  a1.jpg a2.jpg ...
    Bob/    b1.jpg b2.jpg ...

FUNCTIONS YOU CAN CALL
  import face_ai
  face_ai.load()                                   # optional warm-up at startup
  face_ai.identify_person(timeout=5)               # -> "Alice" / "Unknown" / None (no face)
  face_ai.train_from_camera("Alice")               # train one person with the camera
  face_ai.train_from_folder("people/")             # train many people from pictures
  face_ai.run_detection(show=True)                 # live recognition (press q to quit)
  face_ai.recognize_image("photo.jpg")             # faces in a photo
  face_ai.list_faces()                             # {"Alice": 24, "Bob": 18}
  face_ai.delete_face("Bob")
"""

import os
import pickle
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# =============================================================================
# SETTINGS (the only part you normally need to change)
# =============================================================================
data_dir = Path(__file__).resolve().parent / "face_data"    # everything is saved here
model_dir = data_dir / "models"
db_file = data_dir / "faces.pkl"
unknown_dir = data_dir / "unknown_faces"

camera_index = 0            # 0 = first webcam. Use "picamera" to force a Pi ribbon camera.
frame_width = 640           # camera resolution (smaller = faster)
frame_height = 480
flip_camera = False         # True = mirror the camera image

detect_width = 320          # frames are shrunk to this width before finding faces (speed!)
detect_score = 0.7          # how sure the detector must be that it is a face (0-1)
detect_every = 2            # find faces on every Nth frame
recog_every = 10            # re-check an already-tracked face every N detections
min_votes = 3               # a person is "confirmed" after this many agreeing looks
min_recog_face = 50         # ignore faces narrower than this many pixels (too far away)

match_threshold = 0.40      # similarity needed to say "this is Alice". Higher = stricter.
max_samples_per_person = 60 # more than this does not help and slows matching

announce_cooldown = 30      # seconds before on_face() fires again for the same name
save_unknown_faces = False   # save snapshots of unknown faces so you can label them later

min_train_face = 90         # camera training: face must be at least this wide
blur_min = 25               # camera training: sharpness needed
capture_gap = 1.0           # camera training: seconds between photos
same_pose = 0.90            # camera training: skip photos more similar than this

image_types = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

model_urls = {
    "yunet.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "sface.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

train_prompts = [
    "Look straight at the camera", "Turn your head slightly left", "Turn your head slightly right",
    "Tilt your head up a little", "Tilt your head down a little", "Smile!",
    "Neutral face, look straight", "Turn slightly left and smile", "Turn slightly right and smile",
    "Move a bit closer", "Move a bit back", "Look straight again",
]

# =============================================================================
# LOADING (models + database are loaded once, then reused)
# =============================================================================
state = {"ready": False, "detector": None, "recognizer": None,
         "people": {}, "seen": set(), "matrix": None, "slices": {}}
# people: name -> array of embeddings, seen: images already trained


def download_models():
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in model_urls.items():
        path = model_dir / filename
        if path.exists() and path.stat().st_size > 100_000:
            continue
        print(f"[face_ai] Downloading {filename} (first run only)...")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        except Exception as error:
            raise RuntimeError(f"Could not download {filename}: {error}\n"
                               f"Download it manually from {url}\nand save it as {path}")
        if path.stat().st_size < 100_000:
            path.unlink()
            raise RuntimeError(f"{filename} download looks broken. Download it manually from {url}")


def rebuild_index():
    """Stack everyone's embeddings in ONE matrix so matching is a single fast multiplication."""
    arrays, slices, position = [], {}, 0
    for name in sorted(state["people"]):
        array = state["people"][name]
        arrays.append(array)
        slices[name] = (position, position + len(array))
        position += len(array)
    state["matrix"] = np.vstack(arrays).astype(np.float32) if arrays else np.zeros((0, 128), np.float32)
    state["slices"] = slices


def save_database():
    data_dir.mkdir(parents=True, exist_ok=True)
    temp_file = db_file.with_suffix(".tmp")
    with open(temp_file, "wb") as file:
        pickle.dump({"people": state["people"], "seen": state["seen"]}, file)
    os.replace(temp_file, db_file)          # safe save, never leaves a half-written file
    rebuild_index()


def load():
    """Load models and database. Called automatically, but you can call it at startup to warm up."""
    if state["ready"]:
        return
    cv2.setNumThreads(4)
    download_models()
    state["detector"] = cv2.FaceDetectorYN.create(
        str(model_dir / "yunet.onnx"), "", (detect_width, detect_width * 3 // 4), detect_score, 0.3, 5000)
    state["recognizer"] = cv2.FaceRecognizerSF.create(str(model_dir / "sface.onnx"), "")
    if db_file.exists():
        with open(db_file, "rb") as file:
            data = pickle.load(file)
        state["people"], state["seen"] = data["people"], data["seen"]
    rebuild_index()
    state["ready"] = True


# =============================================================================
# CORE: find faces, make embeddings, match
# =============================================================================
def find_faces(frame, width=detect_width):
    """Return faces as rows of: x, y, w, h, 10 landmark values, score (in original frame size)."""
    frame_h, frame_w = frame.shape[:2]
    scale = min(1.0, width / frame_w)
    small = cv2.resize(frame, (int(frame_w * scale), int(frame_h * scale))) if scale < 1 else frame
    state["detector"].setInputSize((small.shape[1], small.shape[0]))
    _, faces = state["detector"].detect(small)
    if faces is None:
        return []
    faces = faces.copy()
    faces[:, :14] /= scale                  # back to the original frame size
    return faces


def straight_face(frame, face):
    return state["recognizer"].alignCrop(frame, face)       # 112x112 aligned face


def get_embedding(frame, face, mirror=False):
    """Turn a face into 128 numbers. mirror=True uses the flipped face (a free extra sample)."""
    crop = straight_face(frame, face)
    if mirror:
        crop = cv2.flip(crop, 1)
    embedding = state["recognizer"].feature(crop).flatten().astype(np.float32)
    return embedding / (np.linalg.norm(embedding) + 1e-9)


def match_face(embedding):
    """Compare with everyone known. Returns (name or "Unknown", similarity)."""
    if len(state["matrix"]) == 0:
        return "Unknown", 0.0
    similarities = state["matrix"] @ embedding
    best_name, best_score = "Unknown", -1.0
    for name, (start, end) in state["slices"].items():
        score = float(similarities[start:end].max())
        if score > best_score:
            best_name, best_score = name, score
    if best_score < match_threshold:
        return "Unknown", best_score
    return best_name, best_score


def add_samples(name, embeddings):
    new_array = np.vstack(embeddings).astype(np.float32)
    if name in state["people"]:
        new_array = np.vstack([state["people"][name], new_array])
    if len(new_array) > max_samples_per_person:               # keep an evenly spread subset
        keep = np.linspace(0, len(new_array) - 1, max_samples_per_person).astype(int)
        new_array = new_array[keep]
    state["people"][name] = new_array


# =============================================================================
# CAMERA (USB webcam or Pi ribbon camera)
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
                webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always get the newest frame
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

    def read(self):
        if self.webcam is not None:
            ok, frame = self.webcam.read()
            if not ok:
                return None
        else:
            frame = self.picam.capture_array()          # "RGB888" gives OpenCV's BGR order
        return cv2.flip(frame, 1) if flip_camera else frame

    def release(self):
        if self.webcam is not None:
            self.webcam.release()
        if self.picam is not None:
            self.picam.stop()
            self.picam.close()


# =============================================================================
# TRACKER (recognize a face a few times, then just follow it = much faster)
# =============================================================================
def overlap(box_a, box_b):
    """How much two boxes (x, y, w, h) overlap, from 0 to 1."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    inside = width * height
    total = aw * ah + bw * bh - inside
    return inside / total if total > 0 else 0


class Track:
    """One face being followed."""

    def __init__(self, track_id, face):
        self.id = track_id
        self.face = face
        self.box = face[:4]
        self.votes = deque(maxlen=5)    # last few guesses; the majority wins
        self.name = None
        self.score = 0.0
        self.last_seen = 0
        self.last_recog = -999
        self.announced = False
        self.saved_unknown = False

    @property
    def stable(self):
        return len(self.votes) >= min_votes

    def update_name(self):
        names = [vote[0] for vote in self.votes]
        self.name = max(set(names), key=names.count)
        scores = [vote[1] for vote in self.votes if vote[0] == self.name]
        self.score = sum(scores) / len(scores)


class Tracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.count = 0

    def update(self, frame, faces):
        """Give it the newest frame + detected faces. Returns the tracks visible right now."""
        self.count += 1
        used_ids = set()
        for face in faces:
            # find the existing track that overlaps this face the most
            best_overlap, track = 0.3, None
            for old_track in self.tracks:
                if old_track.id not in used_ids:
                    amount = overlap(face[:4], old_track.box)
                    if amount > best_overlap:
                        best_overlap, track = amount, old_track
            if track is None:
                track = Track(self.next_id, face)
                self.next_id += 1
                self.tracks.append(track)
            used_ids.add(track.id)
            track.face, track.box, track.last_seen = face, face[:4], self.count

            # run the slower recognition only when needed
            needs_check = not track.stable or self.count - track.last_recog >= recog_every
            if face[2] >= min_recog_face and needs_check:
                track.votes.append(match_face(get_embedding(frame, face)))
                track.last_recog = self.count
                track.update_name()

        self.tracks = [t for t in self.tracks if self.count - t.last_seen <= 10]
        return [t for t in self.tracks if t.last_seen == self.count]


def draw_tracks(frame, tracks):
    for track in tracks:
        x, y, w, h = [int(v) for v in track.box]
        if track.name is None:
            color, label = (0, 200, 255), "..."
        elif track.name == "Unknown":
            color, label = (0, 0, 255), f"Unknown {track.score:.2f}"
        else:
            color, label = (0, 220, 0), f"{track.name} {track.score:.2f}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def save_unknown_face(frame, track):
    unknown_dir.mkdir(parents=True, exist_ok=True)
    x, y, w, h = [int(v) for v in track.box]
    pad = int(w * 0.2)
    frame_h, frame_w = frame.shape[:2]
    crop = frame[max(0, y - pad):min(frame_h, y + h + pad), max(0, x - pad):min(frame_w, x + w + pad)]
    if crop.size:
        cv2.imwrite(str(unknown_dir / f"unknown_{datetime.now():%Y%m%d_%H%M%S}_{track.id}.jpg"), crop)


# =============================================================================
# 1) LIVE RECOGNITION
# =============================================================================
def run_detection(show=True, on_face=None, duration=None, stop_event=None):
    """
    Watch the camera and recognize faces.
      show        True = show a window (press q to quit). False = no screen needed.
      on_face     function(name, score) called when someone is confirmed (e.g. to greet them)
      duration    stop after this many seconds (None = run until stopped)
      stop_event  a threading.Event; call .set() on it to stop from another thread
    Returns the set of names that were seen.
    """
    load()
    camera = Camera()
    tracker = Tracker()
    tracks = []
    names_seen = set()
    last_announced = {}
    last_unknown_saved = 0
    start_time = time.time()
    fps, previous_time, frame_number = 0.0, time.time(), 0

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if duration is not None and time.time() - start_time > duration:
                break
            frame = camera.read()
            if frame is None:
                continue

            frame_number += 1
            if (frame_number - 1) % detect_every == 0:
                tracks = tracker.update(frame, find_faces(frame))

            for track in tracks:
                if track.stable and not track.announced:
                    track.announced = True
                    names_seen.add(track.name)
                    if time.time() - last_announced.get(track.name, 0) > announce_cooldown:
                        last_announced[track.name] = time.time()
                        if on_face:
                            on_face(track.name, track.score)
                if (save_unknown_faces and track.stable and track.name == "Unknown"
                        and not track.saved_unknown and time.time() - last_unknown_saved > 5):
                    track.saved_unknown = True
                    last_unknown_saved = time.time()
                    save_unknown_face(frame, track)

            if show:
                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - previous_time, 0.001)
                previous_time = now
                draw_tracks(frame, tracks)
                cv2.putText(frame, f"FPS {fps:.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.imshow("Face Detection (q = quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        if show:
            cv2.destroyAllWindows()
    return names_seen


def identify_person(timeout=5, show=False):
    """
    Look through the camera for up to `timeout` seconds and answer: who is this?
    Returns a name, "Unknown", or None if no face was seen. Great for voice commands.
    """
    load()
    camera = Camera()
    tracker = Tracker()
    start_time = time.time()
    try:
        while time.time() - start_time < timeout:
            frame = camera.read()
            if frame is None:
                continue
            tracks = tracker.update(frame, find_faces(frame))
            if show:
                draw_tracks(frame, tracks)
                cv2.imshow("Who is this?", frame)
                cv2.waitKey(1)
            confirmed = [t for t in tracks if t.stable]
            if confirmed:
                biggest = max(confirmed, key=lambda t: t.box[2] * t.box[3])   # closest face
                return biggest.name
        return None
    finally:
        camera.release()
        if show:
            cv2.destroyAllWindows()


def shrink(image, max_side):
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    return cv2.resize(image, (int(width * scale), int(height * scale))) if scale < 1 else image


def recognize_image(path):
    """Recognize every face in a photo. Returns [{'name', 'score', 'box'}, ...]."""
    load()
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    image = shrink(image, 1280)
    results = []
    for face in find_faces(image, 800):
        name, score = match_face(get_embedding(image, face))
        results.append({"name": name, "score": round(score, 3), "box": [int(v) for v in face[:4]]})
    return results


# =============================================================================
# 2) BULK TRAINING FROM A FOLDER
# =============================================================================
def name_from_filename(path):
    """carol_2.jpg -> carol"""
    text = path.stem
    return text.rstrip("0123456789").rstrip("_- ") or text


def train_from_folder(folder, force=False, verbose=True):
    """
    Train from pictures: folder/PersonName/picture.jpg
      force=False  only NEW pictures are processed (re-running is fast)
      force=True   forget these people and learn them again from scratch
    Returns a summary dictionary.
    """
    load()
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    # make a list of (person name, picture path)
    pictures = []
    for item in sorted(folder.iterdir()):
        if item.is_dir():
            pictures += [(item.name, f) for f in sorted(item.rglob("*")) if f.suffix.lower() in image_types]
        elif item.suffix.lower() in image_types:
            pictures.append((name_from_filename(item), item))

    if force:
        for name in {name for name, _ in pictures}:
            state["people"].pop(name, None)

    new_embeddings = {}
    skipped, no_face, multi_face = 0, [], 0
    for name, path in pictures:
        key = f"{path.resolve()}|{path.stat().st_size}|{int(path.stat().st_mtime)}"
        if not force and key in state["seen"]:
            skipped += 1
            continue
        state["seen"].add(key)

        image = cv2.imread(str(path))
        faces = find_faces(shrink(image, 1280), 800) if image is not None else []
        if len(faces) == 0:
            no_face.append(str(path))
            if verbose:
                print(f"  [no face] {path}")
            continue
        if len(faces) > 1:
            multi_face += 1                                  # we use the biggest face only
        image = shrink(image, 1280)
        face = max(faces, key=lambda f: f[2] * f[3])
        new_embeddings.setdefault(name, []).extend(
            [get_embedding(image, face), get_embedding(image, face, mirror=True)])
        if verbose:
            print(f"  [ok]      {name}: {path.name}")

    for name, embeddings in new_embeddings.items():
        add_samples(name, embeddings)
    save_database()

    summary = {"people_updated": sorted(new_embeddings),
               "images_used": sum(len(e) // 2 for e in new_embeddings.values()),
               "skipped_already_trained": skipped,
               "no_face_found": no_face,
               "multi_face_images": multi_face}
    if verbose:
        print(f"[face_ai] Done: {summary['images_used']} new images, {skipped} skipped, "
              f"{len(no_face)} without a face.")
    return summary


# =============================================================================
# 3) TRAIN ONE PERSON WITH THE CAMERA
# =============================================================================
def check_quality(frame, face):
    """Is this a good training photo? Returns (ok, advice)."""
    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = [int(v) for v in face[:4]]
    if face[14] < 0.8:
        return False, "Face not clear"
    if w < min_train_face:
        return False, "Move closer"
    if x < 5 or y < 5 or x + w > frame_w - 5 or y + h > frame_h - 5:
        return False, "Keep your whole face in view"
    gray = cv2.cvtColor(frame[max(0, y):y + h, max(0, x):x + w], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112))
    if gray.mean() < 50:
        return False, "Too dark - add light"
    if gray.mean() > 215:
        return False, "Too bright"
    if cv2.Laplacian(gray, cv2.CV_64F).var() < blur_min:
        return False, "Hold still (blurry)"
    return True, ""


def make_side_panel(height, live_face, saved_faces, total):
    """Right-hand panel: live face next to last saved face, thumbnails and a progress bar."""
    panel_width = 300
    panel = np.full((height, panel_width, 3), 30, np.uint8)

    def paste(image, x, y, size):
        panel[y:y + size, x:x + size] = cv2.resize(image, (size, size))

    cv2.putText(panel, "LIVE", (45, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(panel, "LAST SAVED", (170, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    if live_face is not None:
        paste(live_face, 10, 30, 130)
    if saved_faces:
        paste(saved_faces[-1], 160, 30, 130)
    for index, saved in enumerate(saved_faces):
        row, column = divmod(index, 4)
        y = 185 + row * 72
        if y + 66 > height - 40:
            break
        paste(saved, 10 + column * 72, y, 66)

    progress = len(saved_faces) / max(total, 1)
    cv2.rectangle(panel, (10, height - 30), (panel_width - 10, height - 12), (80, 80, 80), 1)
    cv2.rectangle(panel, (10, height - 30), (10 + int((panel_width - 20) * progress), height - 12), (0, 200, 0), -1)
    cv2.putText(panel, f"{len(saved_faces)}/{total}", (panel_width // 2 - 20, height - 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return panel


def train_from_camera(name, samples=12, show=True, on_prompt=None, timeout=120, replace=False):
    """
    Teach ONE person using the camera. Photos are taken automatically while it tells you how to move.
    Only sharp, well-lit, different-looking shots are kept.
      name       the person's name
      samples    how many photos to take
      show       True = window with live view and saved faces side by side. False = no screen.
      on_prompt  function(text) called with each instruction (connect your text-to-speech here)
      timeout    give up after this many seconds
      replace    True = forget old data of this person first
    Returns how many photos were saved.
    """
    load()
    name = name.strip()
    if not name:
        raise ValueError("Please give a name.")

    camera = Camera()
    embeddings = []          # what we save (normal + mirrored)
    kept = []                # normal embeddings only, used to check photos are different enough
    saved_faces = []         # small pictures for the side panel
    start_time = time.time()
    last_photo_time = 0.0
    last_prompt = None
    stopped_early = False

    def say(text):
        print(f"[face_ai] {text}")
        if on_prompt:
            on_prompt(text)

    say(f"Training {name}. I will take {samples} photos.")
    try:
        while len(saved_faces) < samples and time.time() - start_time < timeout:
            frame = camera.read()
            if frame is None:
                continue

            prompt = train_prompts[len(saved_faces) % len(train_prompts)]
            if prompt != last_prompt:
                say(prompt)
                last_prompt = prompt

            faces = find_faces(frame)
            status, live_face, box = prompt, None, None
            if len(faces) == 0:
                status = "No face found"
            elif len(faces) > 1:
                status = "Only one person please"
            else:
                face = faces[0]
                box = [int(v) for v in face[:4]]
                live_face = straight_face(frame, face)
                ok, advice = check_quality(frame, face)
                if not ok:
                    status = advice
                elif time.time() - last_photo_time >= capture_gap:
                    embedding = get_embedding(frame, face)
                    stuck = time.time() - last_photo_time > 6     # relax the variety rule if stuck
                    too_similar = kept and max(float(np.dot(k, embedding)) for k in kept) > same_pose
                    if too_similar and not stuck:
                        status = "Change your pose a little"
                    else:
                        kept.append(embedding)
                        embeddings += [embedding, get_embedding(frame, face, mirror=True)]
                        saved_faces.append(live_face.copy())
                        last_photo_time = time.time()
                        print(f"[face_ai] saved photo {len(saved_faces)}/{samples}")

            if show:
                view = frame.copy()
                if box:
                    cv2.rectangle(view, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 220, 0), 2)
                cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(view, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                panel = make_side_panel(view.shape[0], live_face, saved_faces, samples)
                cv2.imshow(f"Training: {name} (q = stop)", np.hstack([view, panel]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stopped_early = True
                    break
    finally:
        camera.release()
        if show:
            cv2.destroyAllWindows()

    if len(saved_faces) < 3:
        say("Not enough good photos, nothing saved. Try better light and look at the camera.")
        return 0
    if replace:
        state["people"].pop(name, None)
    add_samples(name, embeddings)
    save_database()
    say(f"Saved {len(saved_faces)} photos of {name}." + (" (stopped early)" if stopped_early else ""))
    return len(saved_faces)


# =============================================================================
# SMALL HELPERS
# =============================================================================
def list_faces():
    """Returns {name: number_of_samples}."""
    load()
    return {name: len(array) for name, array in sorted(state["people"].items())}


def delete_face(name):
    """Forget a person. Returns True if they existed."""
    load()
    if name not in state["people"]:
        return False
    del state["people"][name]
    save_database()
    return True
