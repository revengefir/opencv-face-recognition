import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import face_recognition
import numpy as np
from PIL import Image, ImageOps


DB_DIR = Path(__file__).resolve().parent.parent / "db"


def _encode_image(path):
    with Image.open(path) as source:
        image = np.array(ImageOps.exif_transpose(source).convert("RGB"))
    locations = face_recognition.face_locations(image)
    if locations:
        encodings = face_recognition.face_encodings(image, locations)
        if encodings:
            return encodings[0].tolist()
    print(f"No face encoding found in {path.name}.")
    return None


def _load_cache(path):
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return entries if isinstance(entries, dict) else {}


def _is_current(entry, stamp):
    if not isinstance(entry, dict) or entry.get("stamp") != stamp:
        return False
    # A null encoding records a photo where no face was detected.
    vector = entry.get("encoding", [])
    return vector is None or (
        isinstance(vector, list)
        and len(vector) == 128
        and all(isinstance(value, (int, float)) for value in vector)
    )


def _save_cache(path, entries):
    # Replace only after a complete write, so interrupted runs keep the old cache.
    temp = NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    try:
        with temp:
            json.dump(entries, temp)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def faceEncodings():
    print("Processing faces...")
    cache_path = DB_DIR / ".face-cache-v1.json"
    previous = _load_cache(cache_path)
    current = {}
    known_face_encodings = []
    known_face_names = []

    for folder in sorted(DB_DIR.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.name.startswith("."):
                continue
            # The relative path stores the person's name as well as the filename.
            key = path.relative_to(DB_DIR).as_posix()
            stat = path.stat()
            stamp = [stat.st_mtime_ns, stat.st_size]
            entry = previous.get(key)
            if not _is_current(entry, stamp):
                try:
                    entry = {"stamp": stamp, "encoding": _encode_image(path)}
                except OSError as error:
                    print(f"Skipping {key}: {error}")
                    continue
            current[key] = entry
            if entry["encoding"] is not None:
                known_face_encodings.append(np.asarray(entry["encoding"], dtype=float))
                known_face_names.append(folder.name)

    # Rebuilding from the scan drops deleted photos and folders.
    if current != previous or not cache_path.exists():
        try:
            _save_cache(cache_path, current)
        except OSError as error:
            print(f"Could not save face cache: {error}")
    print("Face encodings ready!")
    return known_face_encodings, known_face_names
