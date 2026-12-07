"""Evaluate a saved policy on the fixed test split."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch

from inspection_data import PROJECT, file_hash, load_cases, read_json, write_json
from inspection_policy import ALGORITHMS, detector_device, evaluate, make_env, versions, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--detector-device", help="Default: the detector device used for training")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    run = read_json(checkpoint.parent / "run.json")
    if run["status"] != "completed":
        raise ValueError("The policy run has no completed run record.")
    experiment, profile = run["experiment"], run["profile"]
    settings = run["settings"]
    detector = (PROJECT / settings["detector"]["weights"]).resolve()
    if file_hash(detector) != run["detector_sha256"]:
        raise ValueError("The current detector checkpoint differs from the one used for training.")

    torch.set_num_threads(settings["rl_threads"])
    algorithm = ALGORITHMS[settings["experiments"][experiment]["algorithm"]]
    policy = algorithm.load(checkpoint, device="cpu")
    device = detector_device(args.detector_device or run["detector_device"])
    cases, cache, weights_sha = load_cases(settings, profile, "test", device)
    if weights_sha != run["detector_sha256"]:
        raise ValueError("The detector checkpoint changed during test preparation.")
    env = make_env(cases, settings, experiment)
    try:
        metrics, rows = evaluate(policy, env)
    finally:
        env.close()
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    result_dir = PROJECT / settings["paths"]["results"] / profile / experiment / checkpoint.parent.name / f"{checkpoint.stem}_{suffix}"
    result_dir.mkdir(parents=True)
    write_rows(result_dir / "predictions.csv", rows)
    write_json(result_dir / "metrics.json", {
        "split": "test", "profile": profile, "experiment": experiment,
        "seed": run["seed"], "checkpoint": checkpoint.name, "run": checkpoint.parent.name,
        "checkpoint_sha256": file_hash(checkpoint), "detector_sha256": weights_sha,
        "detector_device": device, "test_cache": cache.name, "versions": versions(), **metrics,
    })
    print(
        f"test n={metrics['images']:,}, localized={metrics['localized_fire_rate']:.3f},"
        f" false_alarm={metrics['false_alarm_rate']:.3f}, balanced={metrics['balanced_success']:.3f}",
        flush=True,
    )
    print(f"Results: {result_dir}", flush=True)


if __name__ == "__main__":
    main()
