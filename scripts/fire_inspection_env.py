"""Gymnasium environment for fire inspection using cached YOLO detections."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces


BoxXYXY = tuple[float, float, float, float]
PixelBounds = tuple[int, int, int, int]
VIEW_NAMES = ("full", "upper_left", "upper_right", "lower_left", "lower_right")
MAX_CROPS = 2

FIRE = 0
NO_FIRE = 1


def view_bounds(width: int, height: int) -> tuple[PixelBounds, ...]:
    """Return the whole image and four overlapping, 60%-size corner crops."""
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive.")
    crop_width, crop_height = ceil(0.6 * width), ceil(0.6 * height)
    right, bottom = width - crop_width, height - crop_height
    return (
        (0, 0, width, height),
        (0, 0, crop_width, crop_height),
        (right, 0, width, crop_height),
        (0, bottom, crop_width, height),
        (right, bottom, width, height),
    )


def project_box(
    xyxy: BoxXYXY, region: PixelBounds, width: int, height: int
) -> BoxXYXY | None:
    """Convert crop-local pixel coordinates to normalized original coordinates."""
    left, top, right, bottom = region
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("The view must be inside the original image.")
    x1, y1, x2, y2 = xyxy
    if not all(isfinite(v) for v in xyxy):
        raise ValueError("Box coordinates must be finite.")
    projected = (
        min(max(left + x1, left), right) / width,
        min(max(top + y1, top), bottom) / height,
        min(max(left + x2, left), right) / width,
        min(max(top + y2, top), bottom) / height,
    )
    return projected if projected[0] < projected[2] and projected[1] < projected[3] else None


def _valid_box(box: BoxXYXY) -> bool:
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1


@dataclass(frozen=True, slots=True)
class Detection:
    """One fire prediction in normalized original-image coordinates."""

    box: BoxXYXY
    confidence: float

    def __post_init__(self) -> None:
        if not _valid_box(self.box) or not 0 <= self.confidence <= 1:
            raise ValueError("A detection needs a normalized box and confidence in [0, 1].")


@dataclass(frozen=True, slots=True)
class InspectionCase:
    """A photo's best fire detection per view, ordered as VIEW_NAMES."""

    image_id: str
    detections: tuple[Detection | None, ...]
    fire_labels: tuple[BoxXYXY, ...]

    def __post_init__(self) -> None:
        if len(self.detections) != len(VIEW_NAMES):
            raise ValueError("Provide one detection or None for each of the five views.")
        if not all(_valid_box(box) for box in self.fire_labels):
            raise ValueError("Fire labels must use normalized original-image xyxy coordinates.")


def _iou(a: BoxXYXY, b: BoxXYXY) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


class FireInspectionEnv(gym.Env[np.ndarray, int]):
    """Choose whether to finish or reveal a crop from a static image."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cases: Sequence[InspectionCase],
        reward_mode: Literal["dense", "sparse"] = "dense",
        *,
        crop_cost: float = 0.05,
        match_iou: float = 0.5,
        fallback_confidence: float = 0.25,
    ) -> None:
        super().__init__()
        if not cases:
            raise ValueError("At least one inspection case is required.")
        if reward_mode not in ("dense", "sparse"):
            raise ValueError("reward_mode must be 'dense' or 'sparse'.")
        if not isfinite(crop_cost) or crop_cost < 0:
            raise ValueError("crop_cost must be finite and nonnegative.")
        if not (0 < match_iou <= 1 and 0 <= fallback_confidence <= 1):
            raise ValueError("Invalid match_iou or fallback_confidence.")

        self.cases = tuple(cases)
        self.reward_mode = reward_mode
        self.crop_cost = float(crop_cost)
        self.match_iou = float(match_iou)
        self.fallback_confidence = float(fallback_confidence)
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(15,), dtype=np.float32)

        self._case = self.cases[0]
        self._representative: Detection | None = None
        self._scores = np.zeros(5, dtype=np.float32)
        self._seen = np.zeros(4, dtype=np.float32)
        self._crop_count = 0
        self._finished = True

    def reset(
        self, *, seed: int | None = None, options: Mapping | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if options is not None and "case_index" in options:
            index = options["case_index"]
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise TypeError("case_index must be an integer.")
            if not 0 <= index < len(self.cases):
                raise IndexError("case_index is outside the dataset.")
        else:
            index = int(self.np_random.integers(len(self.cases)))

        self._case = self.cases[index]
        self._representative = self._case.detections[0]
        self._scores.fill(0.0)
        self._seen.fill(0.0)
        if self._representative is not None:
            self._scores[0] = self._representative.confidence
        self._crop_count = 0
        self._finished = False
        return self._observation(), {"image_id": self._case.image_id}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._finished:
            raise RuntimeError("Call reset() before starting the next episode.")
        if not self.action_space.contains(action):
            raise ValueError(f"Action outside Discrete(6): {action!r}")
        action = int(action)
        if action in (FIRE, NO_FIRE):
            return self._finish(action == FIRE, fallback=False)
        if self._crop_count == MAX_CROPS:
            detection = self._representative
            predicts_fire = detection is not None and detection.confidence >= self.fallback_confidence
            return self._finish(predicts_fire, fallback=True)

        before = self._match_iou()
        self._crop_count += 1
        region = action - 2
        repeat = bool(self._seen[region])
        self._seen[region] = 1.0
        if not repeat:
            candidate = self._case.detections[region + 1]
            if candidate is not None:
                self._scores[region + 1] = candidate.confidence
                if self._representative is None or candidate.confidence > self._representative.confidence:
                    self._representative = candidate

        after = self._match_iou()
        delta = after - before
        reward = delta - self.crop_cost if self.reward_mode == "dense" else 0.0
        info = {
            "image_id": self._case.image_id,
            "view": VIEW_NAMES[region + 1],
            "crop_count": self._crop_count,
            "repeated_crop": repeat,
            "iou_delta": delta,
            "crop_reward": reward,
        }
        return self._observation(), reward, False, False, info

    def _observation(self) -> np.ndarray:
        observation = np.empty(15, dtype=np.float32)
        observation[:5] = self._scores
        observation[5:9] = self._seen
        observation[9] = (MAX_CROPS - self._crop_count) / MAX_CROPS
        observation[10] = self._representative is not None
        observation[11:] = self._representative.box if self._representative else 0.0
        return observation

    def _match_iou(self) -> float:
        if self._representative is None:
            return 0.0
        return max(
            (_iou(self._representative.box, box) for box in self._case.fire_labels),
            default=0.0,
        )

    def _finish(self, predicts_fire: bool, *, fallback: bool) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._finished = True
        has_fire = bool(self._case.fire_labels)
        overlap = self._match_iou()
        if has_fire:
            if predicts_fire and overlap >= self.match_iou:
                outcome, reward = "correct_fire", 2.0
            elif predicts_fire:
                outcome, reward = "incorrect_location", -3.0
            else:
                outcome, reward = "miss", -3.0
        elif predicts_fire:
            outcome, reward = "false_alarm", -2.0
        else:
            outcome, reward = "correct_no_fire", 1.0

        info = {
            "image_id": self._case.image_id,
            "has_fire": has_fire,
            "predicts_fire": predicts_fire,
            "predicted_box": self._representative.box if predicts_fire and self._representative else None,
            "iou": overlap,
            "outcome": outcome,
            "is_success": outcome in ("correct_fire", "correct_no_fire"),
            "crop_count": self._crop_count,
            "fallback": fallback,
            "terminal_reward": reward,
        }
        return self._observation(), reward, True, False, info
