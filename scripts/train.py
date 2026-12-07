"""Train one of the four fire-inspection policies."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from inspection_data import DEFAULT_CONFIG, PROJECT, load_cases, read_json, write_json
from inspection_policy import ALGORITHMS, detector_device, evaluate, make_env, new_policy, versions, write_rows


class ValidationCallback(BaseCallback):
    def __init__(self, environment, run_dir, interval):
        super().__init__()
        self.environment = environment
        self.run_dir = run_dir
        self.interval = interval
        self.last_evaluated_step = 0
        self.best = None
        self.rows = []

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # The previous rollout's updates have already been applied.
        if self.num_timesteps >= self.last_evaluated_step + self.interval:
            self._validate()

    def _on_training_end(self):
        if self.last_evaluated_step != self.num_timesteps:
            self._validate()

    def _validate(self):
        self.last_evaluated_step = self.num_timesteps
        metrics, _ = evaluate(self.model, self.environment)
        row = {"step": self.num_timesteps, **metrics}
        self.rows.append(row)
        write_rows(self.run_dir / "validation.csv", self.rows)
        score = (metrics["balanced_success"], -metrics["false_alarm_rate"], -metrics["mean_crop_count"])
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.run_dir / "best.zip")
            write_json(self.run_dir / "best_validation.json", row)
        print(
            f"step={self.num_timesteps:,} val balanced={metrics['balanced_success']:.3f}"
            f" localized={metrics['localized_fire_rate']:.3f} false_alarm={metrics['false_alarm_rate']:.3f}",
            flush=True,
        )


def _plot(run_dir, validation):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with (run_dir / "train.monitor.csv").open(encoding="utf-8", newline="") as handle:
        next(handle)  # Monitor writes metadata before the CSV header.
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    if rows:
        train_steps = np.cumsum([int(row["l"]) for row in rows])
        window = min(50, max(1, len(rows) // 5))
        kernel = np.full(window, 1.0 / window)
        for axis, field, title in [
            (axes[0, 0], "r", "Episode reward"),
            (axes[0, 1], "l", "Episode length"),
            (axes[1, 0], "is_success", "Training success rate"),
        ]:
            series = [float(row[field] == "True") if field == "is_success" else float(row[field]) for row in rows]
            axis.plot(train_steps[window-1:], np.convolve(series, kernel, mode="valid"))
            axis.set_title(f"{title} (mean of {window} episodes)")
            axis.set_xlabel("Environment steps")
            axis.grid(alpha=0.25)
    ax = axes[1, 1]
    for field, label in [
        ("localized_fire_rate", "Localized fire"),
        ("false_alarm_rate", "False alarm"),
        ("balanced_success", "Balanced success"),
    ]:
        ax.plot([row["step"] for row in validation], [row[field] for row in validation], marker="o", label=label)
    ax.set(title="Validation", xlabel="Environment steps", ylim=(-0.03, 1.03))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(run_dir / "learning_curves.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--profile", default="full")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--detector-device", default="auto", help="YOLO device: auto, cpu, or a CUDA index")
    args = parser.parse_args()

    settings = read_json(args.config)
    if args.experiment not in settings["experiments"] or args.profile not in settings["profiles"]:
        parser.error(f"Experiments: {', '.join(settings['experiments'])}. Profiles: {', '.join(settings['profiles'])}.")
    seed = settings["seed"] if args.seed is None else args.seed
    budget = settings["profiles"][args.profile]
    if budget["steps"] < 4 or budget["eval_every"] < 1:
        parser.error("The step budget must be at least 4, and the evaluation interval must be positive.")
    if budget["steps"] % budget["rollout_steps"] or budget["steps"] % 4:
        parser.error("The step budget must be divisible by the rollout length and DQN training frequency (4).")

    torch.set_num_threads(settings["rl_threads"])
    device = detector_device(args.detector_device)
    started = perf_counter()
    train_cases, train_cache, weights_sha = load_cases(settings, args.profile, "train", device)
    val_cases, val_cache, val_weights_sha = load_cases(settings, args.profile, "val", device)
    if val_weights_sha != weights_sha:
        raise RuntimeError("Detector weights changed while preparing train and validation data.")

    train_env = make_env(train_cases, settings, args.experiment)
    evaluation_env = make_env(val_cases, settings, args.experiment)
    check_env(train_env)
    run_id = datetime.now(timezone.utc).strftime(f"seed-{seed}_%Y%m%dT%H%M%S_%fZ")
    run_dir = PROJECT / settings["paths"]["outputs"] / args.profile / args.experiment / run_id
    run_dir.mkdir(parents=True)
    metadata = {
        "status": "running", "experiment": args.experiment, "profile": args.profile, "seed": seed,
        "detector_device": device, "detector_sha256": weights_sha,
        "train_cache": train_cache.name, "validation_cache": val_cache.name,
        "train_images": len(train_cases), "validation_images": len(val_cases),
        "versions": versions(), "settings": settings,
    }
    write_json(run_dir / "run.json", metadata)
    monitored = Monitor(
        train_env, str(run_dir / "train.monitor.csv"),
        info_keywords=("is_success", "crop_count", "fallback", "outcome"),
    )
    callback = ValidationCallback(evaluation_env, run_dir, budget["eval_every"])
    try:
        model = new_policy(monitored, settings, args.experiment, args.profile, seed)
        model.learn(total_timesteps=budget["steps"], callback=callback)
        model.save(run_dir / "last.zip")
        best_path = run_dir / "best.zip"
        reloaded = ALGORITHMS[settings["experiments"][args.experiment]["algorithm"]].load(best_path, device="cpu")
        obs, _ = evaluation_env.reset(options={"case_index": 0})
        action, _ = reloaded.predict(obs, deterministic=True)
        if not evaluation_env.action_space.contains(action.item()):
            raise RuntimeError("Reloaded policy did not return a valid action.")
        _plot(run_dir, callback.rows)
        metadata.update(status="completed", environment_steps=model.num_timesteps)
    finally:
        monitored.close()
        evaluation_env.close()
        if metadata["status"] != "completed":
            metadata["status"] = "incomplete"
        metadata["elapsed_seconds"] = round(perf_counter() - started, 3)
        write_json(run_dir / "run.json", metadata)
    print(f"Checkpoint: {best_path}", flush=True)


if __name__ == "__main__":
    main()
