"""Shared policy setup, evaluation metrics and CSV output."""

import csv
import sys
from importlib.metadata import version

import torch
from stable_baselines3 import A2C, DQN, PPO

from fire_inspection_env import FireInspectionEnv

ALGORITHMS = {"DQN": DQN, "PPO": PPO, "A2C": A2C}


def versions():
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "gymnasium": version("gymnasium"),
        "stable_baselines3": version("stable-baselines3"),
        "ultralytics": version("ultralytics"),
    }


def detector_device(requested):
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return requested


def make_env(cases, settings, experiment):
    reward = settings["experiments"][experiment]["reward"]
    return FireInspectionEnv(cases, reward, **settings["environment"])


def new_policy(environment, settings, experiment, profile, seed):
    algorithm = settings["experiments"][experiment]["algorithm"]
    budget = settings["profiles"][profile]
    if algorithm == "DQN":
        parameters = {
            "buffer_size": budget["dqn_buffer"],
            "learning_starts": budget["dqn_warmup"],
            "train_freq": 4,
            "batch_size": budget["batch_size"],
            "target_update_interval": 512,
            "exploration_fraction": 0.4,
        }
    else:
        parameters = {"n_steps": budget["rollout_steps"]}
        if algorithm == "PPO":
            parameters.update(batch_size=budget["batch_size"], n_epochs=4)
    return ALGORITHMS[algorithm](
        "MlpPolicy", environment, learning_rate=3e-4, gamma=0.99,
        seed=seed, device="cpu", verbose=0, **parameters,
    )


def evaluate(policy, environment):
    rows = []
    for index in range(len(environment.cases)):
        obs, _ = environment.reset(options={"case_index": index})
        reward_sum, episode_length = 0.0, 0
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = environment.step(int(action.item()))
            reward_sum += reward
            episode_length += 1
            done = terminated or truncated
        if not terminated:
            raise RuntimeError("An image evaluation must end with a final decision.")
        rows.append({
            "image_id": info["image_id"],
            "has_fire": info["has_fire"],
            "predicts_fire": info["predicts_fire"],
            "outcome": info["outcome"],
            "iou": info["iou"] if info["predicts_fire"] else 0.0,
            "predicted_box_xyxy": info["predicted_box"],
            "crop_count": info["crop_count"],
            "episode_length": episode_length,
            "fallback": info["fallback"],
            "episode_reward": reward_sum,
        })

    positives = [row for row in rows if row["has_fire"]]
    negatives = [row for row in rows if not row["has_fire"]]
    if not positives or not negatives:
        raise ValueError("Evaluation requires images both with and without fire.")
    localized = sum(row["outcome"] == "correct_fire" for row in positives)
    false_alarms = sum(row["predicts_fire"] for row in negatives)
    misses = sum(not row["predicts_fire"] for row in positives)
    location_errors = sum(row["outcome"] == "incorrect_location" for row in positives)
    positive_rate = localized / len(positives)
    false_alarm_rate = false_alarms / len(negatives)
    metrics = {
        "images": len(rows),
        "fire_images": len(positives),
        "nonfire_images": len(negatives),
        "localized_fire_images": localized,
        "false_alarm_images": false_alarms,
        "missed_fire_images": misses,
        "incorrect_location_images": location_errors,
        "localized_fire_rate": positive_rate,
        "false_alarm_rate": false_alarm_rate,
        "miss_rate": misses / len(positives),
        "success_rate": (localized + len(negatives) - false_alarms) / len(rows),
        "balanced_success": (positive_rate + 1 - false_alarm_rate) / 2,
        "mean_fire_iou": sum(row["iou"] for row in positives) / len(positives),
        "mean_crop_count": sum(row["crop_count"] for row in rows) / len(rows),
        "mean_episode_length": sum(row["episode_length"] for row in rows) / len(rows),
        "fallback_rate": sum(row["fallback"] for row in rows) / len(rows),
        "mean_episode_reward": sum(row["episode_reward"] for row in rows) / len(rows),
    }
    return metrics, rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
