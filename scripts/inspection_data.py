"""Resolve FASDD splits and cache the fire detections used by the RL environment."""

import hashlib
import json
import math
import os
import random
import warnings
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from PIL import Image

from fire_inspection_env import Detection, InspectionCase, project_box, view_bounds


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "config" / "experiments.json"
CACHE_FORMAT = 1


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_images(manifest, limit, subset_seed):
    rows = manifest.read_text(encoding="utf-8-sig").splitlines()
    names = [row.strip().replace("\\", "/").rsplit("/", 1)[-1] for row in rows if row.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Empty list or duplicate image in {manifest}")
    if any(name in ("", ".", "..") for name in names):
        raise ValueError(f"Invalid image name in {manifest}")
    if limit is None or limit >= len(names):
        return names
    if limit <= 0:
        raise ValueError("Image limits must be positive or null.")

    # Preserve at least one example of each FASDD scene type when the limit allows it.
    groups = defaultdict(list)
    for name in names:
        groups[name.lower().split("_cv", 1)[0]].append(name)
    rng = random.Random(subset_seed)
    included = {rng.choice(group) for group in groups.values()} if len(groups) <= limit else set()
    candidates = [name for name in names if name not in included]
    included.update(rng.sample(candidates, limit - len(included)))
    return [name for name in names if name in included]


def fire_labels(path, fire_class):
    labels = []
    discarded = False
    for line_number, row in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not row.strip():
            continue
        try:
            category, x, y, w, h = row.split()
            category = int(category)
            x, y, w, h = map(float, (x, y, w, h))
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO label {path}:{line_number}") from exc
        if category != fire_class:
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w < 0 or h < 0:
            raise ValueError(f"Invalid coordinates in {path}:{line_number}")
        box = project_box((x - w / 2, y - h / 2, x + w / 2, y + h / 2), (0, 0, 1, 1), 1, 1)
        if box is None:
            warnings.warn(f"Ignoring an empty fire box in {path}:{line_number}", stacklevel=2)
            discarded = True
        else:
            labels.append(box)
    if discarded and not labels:
        raise ValueError(f"No valid fire box remains in positive image annotation: {path}")
    return tuple(labels)


def _predict_batch(model, names, images_dir, labels_dir, detector, device):
    """Infer on a bounded number of views and restore boxes to the full image."""
    inputs, coordinates, annotations = [], [], []
    for name in names:
        label_path = labels_dir / (Path(name).stem + ".txt")
        annotations.append(fire_labels(label_path, detector["fire_class"]))
        with Image.open(images_dir / name) as photo:
            image = photo.convert("RGB")
        width, height = image.size
        for bounds in view_bounds(width, height):
            crop = image.crop(bounds)
            source_width, source_height = crop.size
            crop.thumbnail((detector["imgsz"], detector["imgsz"]), Image.Resampling.BILINEAR)
            coordinates.append((bounds, width, height, source_width / crop.width, source_height / crop.height))
            inputs.append(crop)

    results = model.predict(
        source=inputs, batch=len(inputs), imgsz=detector["imgsz"], conf=detector["conf"],
        iou=detector["nms_iou"], classes=[detector["fire_class"]], device=device,
        half=detector.get("half_on_cuda", False) and str(device) != "cpu",
        rect=False, verbose=False, save=False,
    )
    detections = []
    for result, (bounds, width, height, sx, sy) in zip(results, coordinates, strict=True):
        boxes = result.boxes.cpu()
        candidates = sorted(
            zip(boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True),
            key=lambda item: item[0], reverse=True,
        )
        best = None
        for confidence, (x1, y1, x2, y2) in candidates:
            box = project_box((x1 * sx, y1 * sy, x2 * sx, y2 * sy), bounds, width, height)
            if box is not None:
                best = [confidence, list(box)]
                break
        detections.append(best)

    for index, name in enumerate(names):
        yield {
            "image_id": name,
            "fire_labels": annotations[index],
            "detections": detections[5 * index:5 * (index + 1)],
        }


def load_cases(settings, profile, split, device):
    dataset = settings["dataset"]
    detector = settings["detector"]
    root = (PROJECT / dataset["root"]).resolve()
    weights = (PROJECT / detector["weights"]).resolve()
    manifest = root / dataset["manifests"][split]
    selected = split_images(manifest, settings["profiles"][profile]["limits"][split], settings["subset_seed"])
    cache_root = PROJECT / settings["paths"]["cache"]
    signature = {
        "format": CACHE_FORMAT,
        "dataset": dataset,
        "split": split,
        "selected_sha256": hashlib.sha256("\n".join(selected).encode()).hexdigest(),
        "detector": detector,
        "weights_sha256": file_hash(weights),
        "ultralytics": version("ultralytics"),
        "device": str(device),
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    cache_root.mkdir(parents=True, exist_ok=True)
    cache = cache_root / f"{split}-{key}.jsonl"
    if not cache.is_file():
        _build_cache(cache, signature, settings, root, weights, selected, device)
    with cache.open(encoding="utf-8") as handle:
        if json.loads(next(handle)) != signature:
            raise ValueError(f"Cache metadata mismatch: {cache}")
        cases = []
        for line in handle:
            row = json.loads(line)
            detections = tuple(
                Detection(tuple(entry[1]), entry[0]) if entry is not None else None
                for entry in row["detections"]
            )
            cases.append(InspectionCase(row["image_id"], detections, tuple(map(tuple, row["fire_labels"]))))
    if [case.image_id for case in cases] != selected:
        raise ValueError(f"Cache image list mismatch: {cache}")
    print(f"{split}: {len(cases):,} cases from {cache}", flush=True)
    return cases, cache, signature["weights_sha256"]


def _build_cache(cache, signature, settings, root, weights, selected, device):
    lock = cache.with_suffix(".lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        if cache.is_file():
            return
        raise RuntimeError(f"Cache is being built or a prior run was interrupted: {lock}") from exc

    pending = cache.with_suffix(".partial")
    try:
        if cache.is_file():
            return
        config_dir = cache.parent / "ultralytics_settings"
        config_dir.mkdir(exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO

        detector = settings["detector"]
        dataset = settings["dataset"]
        model = YOLO(str(weights))
        if model.task != "detect" or model.names.get(detector["fire_class"], "").lower() != "fire":
            raise ValueError("The configured fire class does not match the YOLO checkpoint.")
        print(f"Building {signature['split']} cache for {len(selected):,} images on {device}", flush=True)
        start = perf_counter()
        batch_size = detector["images_per_batch"]
        if batch_size < 1:
            raise ValueError("images_per_batch must be positive.")
        with pending.open("r+b" if pending.exists() else "w+b") as handle:
            completed = _resume_cache(handle, signature, selected)
            if completed:
                print(f"  Resuming at {completed:,}/{len(selected):,} images", flush=True)
            for offset in range(completed, len(selected), batch_size):
                names = selected[offset:offset + batch_size]
                for row in _predict_batch(model, names, root / dataset["images"], root / dataset["labels"], detector, device):
                    handle.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
                handle.flush()
                done = offset + len(names)
                if (offset - completed) % (batch_size * 25) == 0 or done == len(selected):
                    elapsed = perf_counter() - start
                    rate = (done - completed) / max(elapsed, 0.001)
                    print(f"  {done:,}/{len(selected):,} images, {elapsed:.1f}s, {rate:.2f} images/s", flush=True)
            os.fsync(handle.fileno())
        pending.replace(cache)
    finally:
        lock.rmdir()


def _resume_cache(handle, signature, selected):
    """Verify the saved prefix and discard only a trailing incomplete write."""
    first = handle.readline()
    if not first.endswith(b"\n"):
        handle.seek(0)
        handle.truncate()
        handle.write((json.dumps(signature, ensure_ascii=False) + "\n").encode())
        return 0
    if json.loads(first) != signature:
        raise ValueError("The partial cache metadata does not match the requested inputs.")

    completed = 0
    while True:
        position = handle.tell()
        line = handle.readline()
        if not line:
            return completed
        if not line.endswith(b"\n"):
            handle.seek(position)
            handle.truncate()
            return completed
        row = json.loads(line)
        if completed == len(selected) or row["image_id"] != selected[completed]:
            raise ValueError("The partial cache does not match the selected image order.")
        completed += 1
