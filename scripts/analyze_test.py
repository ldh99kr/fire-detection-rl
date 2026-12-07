"""Verify the controlled full test and create the comparison and case figures."""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
FULL = PROJECT / "results" / "full"
ORDER = ("dqn_dense", "dqn_sparse", "ppo_dense", "a2c_dense")
DISPLAY = ("DQN Dense", "DQN Sparse", "PPO Dense", "A2C Dense")
LOCATION_TARGET = 0.85
FALSE_ALARM_TARGET = 0.05


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_directories(log_file):
    lines = log_file.read_text(encoding="utf-8").splitlines()
    if "All four full test evaluations completed." not in lines:
        raise ValueError("The test sweep has not completed.")
    folders = {}
    for line in lines:
        if not line.startswith("Results: "):
            continue
        parts = PurePosixPath(line.removeprefix("Results: ").replace("\\", "/")).parts
        full_index = parts.index("full", parts.index("results"))
        directory = FULL.joinpath(*parts[full_index + 1:])
        metric = read_json(directory / "metrics.json")
        if metric["experiment"] in folders:
            raise ValueError("There must be one test evaluation per experiment.")
        folders[metric["experiment"]] = directory
    if set(folders) != set(ORDER):
        raise ValueError("The test log does not contain exactly the four planned experiments.")
    return folders


def load_predictions(path, manifest):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["image_id"] for row in rows] != manifest:
        raise ValueError(f"Test predictions differ from the fixed manifest: {path}")
    for row in rows:
        for key in ("has_fire", "predicts_fire", "fallback"):
            if row[key] not in ("True", "False"):
                raise ValueError(f"Invalid boolean field {key}: {row['image_id']}")
            row[key] = row[key] == "True"
        for key in ("crop_count", "episode_length"):
            row[key] = int(row[key])
        row["iou"] = float(row["iou"])
        row["episode_reward"] = float(row["episode_reward"])
        row["predicted_box_xyxy"] = ast.literal_eval(row["predicted_box_xyxy"]) if row["predicted_box_xyxy"] else None
        if not (0 <= row["crop_count"] <= 2 and row["episode_length"] == row["crop_count"] + 1):
            raise ValueError(f"Invalid episode length: {row['image_id']}")
    return rows


def test_metrics(rows, original):
    counts = Counter(row["outcome"] for row in rows)
    positives = [row for row in rows if row["has_fire"]]
    negatives = [row for row in rows if not row["has_fire"]]
    localized = counts["correct_fire"] / len(positives)
    fpr = counts["false_alarm"] / len(negatives)
    checks = {
        "images": len(rows),
        "fire_images": len(positives),
        "nonfire_images": len(negatives),
        "localized_fire_images": counts["correct_fire"],
        "false_alarm_images": counts["false_alarm"],
        "missed_fire_images": counts["miss"],
        "incorrect_location_images": counts["incorrect_location"],
        "localized_fire_rate": localized,
        "false_alarm_rate": fpr,
        "miss_rate": counts["miss"] / len(positives),
        "balanced_success": (localized + 1 - fpr) / 2,
        "success_rate": (counts["correct_fire"] + counts["correct_no_fire"]) / len(rows),
        "mean_fire_iou": sum(row["iou"] for row in positives) / len(positives),
        "mean_crop_count": sum(row["crop_count"] for row in rows) / len(rows),
        "mean_episode_length": sum(row["episode_length"] for row in rows) / len(rows),
        "fallback_rate": sum(row["fallback"] for row in rows) / len(rows),
        "mean_episode_reward": sum(row["episode_reward"] for row in rows) / len(rows),
    }
    assert (checks["images"], checks["fire_images"], checks["nonfire_images"]) == (15884, 5449, 10435)
    for name, value in checks.items():
        if not math.isclose(value, original[name], abs_tol=1e-12):
            raise ValueError(f"Inconsistent test metric: {name}")
    checks["meets_both_targets"] = localized >= LOCATION_TARGET and fpr <= FALSE_ALARM_TARGET
    return checks


def training_windows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        next(handle)  # Environment monitor metadata.
        rows = list(csv.DictReader(handle))
    groups = {"first_8192_steps": [], "last_8192_steps": []}
    step = 0
    for row in rows:
        step += int(row["l"])
        if step <= 8192:
            groups["first_8192_steps"].append(row)
        if step > 24576:
            groups["last_8192_steps"].append(row)
    return {
        key: {
            "completed_episodes": len(episodes),
            "mean_reward": sum(float(episode["r"]) for episode in episodes) / len(episodes),
            "mean_episode_length": sum(int(episode["l"]) for episode in episodes) / len(episodes),
            "mean_crop_count": sum(int(episode["crop_count"]) for episode in episodes) / len(episodes),
            "success_rate": sum(episode["is_success"] == "True" for episode in episodes) / len(episodes),
        }
        for key, episodes in groups.items()
    }


def box_iou(a, b):
    intersect = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersect
    return intersect / union


def cached_cases(cache_file, manifest, weights_hash):
    expected_hash = hashlib.sha256("\n".join(manifest).encode()).hexdigest()
    with cache_file.open(encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if (
            header["split"] != "test" or header["weights_sha256"] != weights_hash
            or header["selected_sha256"] != expected_hash
        ):
            raise ValueError("The detector cache does not match the test protocol.")
        cases = [json.loads(line) for line in handle]
    if [case["image_id"] for case in cases] != manifest:
        raise ValueError("The detector test cache differs from the manifest order.")
    for case in cases:
        truth = case["fire_labels"]
        overlaps = [max((box_iou(prediction[1], target) for target in truth), default=0) if prediction else 0
                    for prediction in case["detections"]]
        case["full_iou"] = overlaps[0]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        case["best_available_iou"] = overlaps[best]
        case["best_available_box"] = case["detections"][best][1] if overlaps[best] else None
    return cases


def localization_failures(rows, cache, minimum_iou):
    failed = [(row, case) for row, case in zip(rows, cache, strict=True)
              if row["has_fire"] and row["outcome"] != "correct_fire"]
    available = sum(case["best_available_iou"] >= minimum_iou for _, case in failed)
    return {
        "positive_images_with_failed_localization": len(failed),
        "cached_matching_box_available_but_not_submitted": available,
        "no_matching_box_among_cached_view_representatives": len(failed) - available,
    }


def yolo_reference(cache, confidence, minimum_iou):
    positives = [case for case in cache if case["fire_labels"]]
    negatives = [case for case in cache if not case["fire_labels"]]
    def fires(case):
        full = case["detections"][0]
        return full is not None and full[0] >= confidence
    good = sum(fires(case) and case["full_iou"] >= minimum_iou for case in positives)
    alarms = sum(fires(case) for case in negatives)
    located, fpr = good / len(positives), alarms / len(negatives)
    return {
        "description": "Same YOLO, whole image only, fixed fire confidence threshold from stage 3.",
        "confidence": confidence,
        "localized_fire_images": good,
        "false_alarm_images": alarms,
        "localized_fire_rate": located,
        "false_alarm_rate": fpr,
        "balanced_success": (located + 1 - fpr) / 2,
        "mean_crop_count": 0.0,
    }


def choose_cases(rows, cache, match_iou):
    pairs = list(zip(rows, cache, strict=True))
    queries = [
        ("Crop recovered the flame", lambda r, c: r["outcome"] == "correct_fire" and r["crop_count"] > 0 and c["full_iou"] < match_iou),
        ("Smoke-only false alarm", lambda r, c: r["outcome"] == "false_alarm" and r["image_id"].lower().startswith("smoke_cv")),
        ("Miss with no matching cached box", lambda r, c: r["outcome"] == "miss" and c["best_available_iou"] < match_iou),
        ("Matching cached box not submitted", lambda r, c: r["has_fire"] and r["outcome"] != "correct_fire" and c["best_available_iou"] >= match_iou),
    ]
    return [(title, *pair) for title, condition in queries
            if (pair := next(((r, c) for r, c in pairs if condition(r, c)), None)) is not None]


def interpretation(report):
    entries = {row["experiment"]: row for row in report["experiments"]}
    dense = entries["dqn_dense"]["test"]
    sparse = entries["dqn_sparse"]["test"]
    reference = report["whole_image_yolo_reference"]
    start = entries["dqn_dense"]["training_windows"]["first_8192_steps"]
    end = entries["dqn_dense"]["training_windows"]["last_8192_steps"]
    error = entries["dqn_dense"]["localization_failures"]
    difference = report["paired_experiment_differences"][0]["difference_percentage_points"]["balanced_success"]
    saved_crops = dense["mean_crop_count"] - sparse["mean_crop_count"]
    return {
        "학습_과정": (
            f"DQN Dense의 첫 구간과 마지막 구간에서 평균 보상은 {start['mean_reward']:.2f} → "
            f"{end['mean_reward']:.2f}, 평균 에피소드 길이는 {start['mean_episode_length']:.2f} → "
            f"{end['mean_episode_length']:.2f}스텝, 성공률은 {start['success_rate']:.2%} → "
            f"{end['success_rate']:.2%}였다. 보상 곡선은 각 보상 조건 안에서 해석한다."
        ),
        "보상_비교": (
            f"DQN Dense의 균형 성공률은 Sparse보다 {difference:+.4f}%p였고, "
            f"이미지당 확대 횟수는 {sparse['mean_crop_count']:.3f} → {dense['mean_crop_count']:.3f}회"
            f"(차이 {saved_crops:+.3f}회)였다. 오경보는 {sparse['false_alarm_images']} → {dense['false_alarm_images']}장이었다."
        ),
        "목표와_참고_기준": (
            f"목표는 불꽃 위치 성공률 {report['protocol']['target_localized_fire_rate']:.0%} 이상과 "
            f"비화재 오경보율 {report['protocol']['target_false_alarm_rate_max']:.0%} 이하다. "
            f"네 정책의 목표 충족 여부는 실험별로 기록했다. 동일 YOLO의 전체 이미지 1회 참고 기준"
            f"(신뢰도 {reference['confidence']:.2f})은 위치 성공률 {reference['localized_fire_rate']:.2%}, "
            f"오경보율 {reference['false_alarm_rate']:.2%}, 균형 성공률 {reference['balanced_success']:.2%}였다."
        ),
        "오류_분해": (
            f"DQN Dense의 위치 실패 {error['positive_images_with_failed_localization']}장 중 "
            f"{error['no_matching_box_among_cached_view_representatives']}장에서는 캐시된 다섯 대표 박스 중 "
            f"일치 후보가 없었다. 일치 후보가 있던 나머지 {error['cached_matching_box_available_but_not_submitted']}장은 "
            "최종 제출에서 해당 후보를 놓쳤다. 이 집계는 뷰마다 보관한 대표 박스를 기준으로 한다."
        ),
        "해석_범위": "시드 27의 체크포인트를 동일 테스트 분할에서 평가했다. 오경보는 데이터셋의 fire 정답 라벨을 기준으로 집계했다.",
    }


def figures(experiments, reference, examples, image_dir, output, seed):
    config_dir = PROJECT / "cache" / "matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config_dir))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("FASDD_CV test comparison (15,884 images)")
    series = [item["test"] for item in experiments]
    for axis, key, title, factor, upper in [
        (axes[0, 0], "localized_fire_rate", "Fire localization success (%)", 100, 100),
        (axes[0, 1], "false_alarm_rate", "Non-fire false alarm rate (%)", 100, 5),
        (axes[1, 0], "balanced_success", "Balanced success (%)", 100, 100),
        (axes[1, 1], "mean_crop_count", "Mean crop requests per image", 1, 2),
    ]:
        values = [factor * entry[key] for entry in series]
        bars = axis.bar(DISPLAY, values, color=["#176759", "#78928d", "#4970a1", "#825a96"], width=0.66)
        bars[0].set_edgecolor("#103d36")
        axis.set_title(title)
        line = factor * reference[key]
        if key != "mean_crop_count":
            axis.axhline(line, color="#303030", linestyle="--", linewidth=1, label="Whole-image YOLO")
            axis.legend(loc="lower right", framealpha=0.9, fontsize=9)
        axis.set_ylim(0, max(upper, max(values + [line]) * 1.13))
        axis.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.savefig(output / f"test_comparison_seed{seed}.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle("DQN Dense · Full test cases")
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, (title, row, case) in zip(axes.flat, examples):
        with Image.open(image_dir / row["image_id"]) as photo:
            image = photo.convert("RGB")
        image.thumbnail((800, 520), Image.Resampling.LANCZOS)
        width, height = image.size
        axis.imshow(image)
        markers = [(target, "#43f29e", "-") for target in case["fire_labels"]]
        if row["predicted_box_xyxy"]:
            markers.append((row["predicted_box_xyxy"], "#ff6488", "-"))
        if title == "Matching cached box not submitted":
            markers.append((case["best_available_box"], "#65d8ff", "--"))
        for (x1, y1, x2, y2), color, style in markers:
            axis.add_patch(Rectangle((x1*width, y1*height), (x2-x1)*width, (y2-y1)*height,
                                     edgecolor=color, facecolor="none", linewidth=2, linestyle=style))
        axis.set_title(
            f"{title}\n{row['image_id']} · submitted IoU {row['iou']:.2f} · crops {row['crop_count']}",
            fontsize=10,
        )
    fig.legend(handles=[
        Line2D([0], [0], color="#137a4a", linewidth=2, label="Ground truth"),
        Line2D([0], [0], color="#d62758", linewidth=2, label="Submitted box"),
        Line2D([0], [0], color="#1682ad", linestyle="--", linewidth=2, label="Matching cached candidate"),
    ], loc="outside lower center", ncol=3)
    fig.savefig(output / f"test_cases_seed{seed}.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=FULL / "validation_comparison_seed27.json")
    parser.add_argument("--test-log", type=Path, default=FULL / "test-sweep-seed27.log")
    parser.add_argument("--output-dir", type=Path, default=FULL)
    args = parser.parse_args()
    validation = read_json(args.validation)
    selected = {entry["experiment"]: entry for entry in validation["experiments"]}
    folders = test_directories(args.test_log)
    seed = validation["control"]["seed"]
    baseline = PROJECT / selected["dqn_dense"]["checkpoint"]
    run = read_json(baseline.parent / "run.json")
    settings = run["settings"]
    data = settings["dataset"]
    dataset_root = (PROJECT / data["root"]).resolve()
    manifest_path = dataset_root / data["manifests"]["test"]
    manifest = [Path(row.replace("\\", "/")).name for row in manifest_path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
    if len(manifest) != 15884 or len(set(manifest)) != len(manifest):
        raise ValueError("Unexpected full test manifest size or duplicates.")

    tests = {}
    for key in ORDER:
        directory = folders[key]
        raw = read_json(directory / "metrics.json")
        checkpoint = PROJECT / selected[key]["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        match = raw["checkpoint_sha256"] == digest and raw["run"] == checkpoint.parent.name
        if not match or (raw["experiment"], raw["split"], raw["profile"], raw["seed"]) != (key, "test", "full", seed):
            raise ValueError(f"Incorrect checkpoint or test protocol: {key}")
        tests[key] = raw
    cache_keys = {(m["test_cache"], m["detector_sha256"], m["detector_device"]) for m in tests.values()}
    if len(cache_keys) != 1:
        raise ValueError("All test policies must use the same detector cache.")
    cache_name, weights_hash, device = cache_keys.pop()
    if weights_hash != validation["control"]["detector_sha256"]:
        raise ValueError("The detector differs from the one used in stage 5.")
    cache_file = PROJECT / settings["paths"]["cache"] / cache_name
    cache = cached_cases(cache_file, manifest, weights_hash)
    match_iou = settings["environment"]["match_iou"]
    reference = yolo_reference(cache, settings["environment"]["fallback_confidence"], match_iou)

    experiments = []
    examples = []
    for key in ORDER:
        directory = folders[key]
        rows = load_predictions(directory / "predictions.csv", manifest)
        if any(row["has_fire"] != bool(case["fire_labels"]) for row, case in zip(rows, cache, strict=True)):
            raise ValueError("Test labels differ from the detector cache.")
        metrics = test_metrics(rows, tests[key])
        experiment = selected[key]
        experiments.append({
            "experiment": key, "checkpoint": experiment["checkpoint"],
            "validation_at_best_checkpoint": experiment["validation_at_best_checkpoint"],
            "test": metrics,
            "predictions_csv": (directory / "predictions.csv").relative_to(PROJECT).as_posix(),
            "test_metrics_json": (directory / "metrics.json").relative_to(PROJECT).as_posix(),
            "learning_curves": experiment["learning_curves"],
            "training_windows": training_windows(PROJECT / experiment["training_log"]),
            "localization_failures": localization_failures(rows, cache, match_iou),
        })
        if key == "dqn_dense":
            examples = choose_cases(rows, cache, match_iou)

    scores = {entry["experiment"]: entry["test"] for entry in experiments}
    pairs = (("dqn_dense", "dqn_sparse"), ("dqn_dense", "ppo_dense"), ("dqn_dense", "a2c_dense"))
    comparisons = [{
        "first": a, "second": b,
        "difference_percentage_points": {
            metric: 100 * (scores[a][metric] - scores[b][metric])
            for metric in ("localized_fire_rate", "false_alarm_rate", "balanced_success")
        },
        "difference_mean_crops": scores[a]["mean_crop_count"] - scores[b]["mean_crop_count"],
    } for a, b in pairs]
    report = {
        "stage": 6,
        "protocol": {
            "dataset": "FASDD_CV", "split": "test", "profile": "full", "seed": seed,
            "images": len(manifest), "fire_images": 5449, "nonfire_images": 10435,
            "match_iou": match_iou, "detector_sha256": weights_hash, "test_cache": cache_name,
            "detector_device": device,
            "target_localized_fire_rate": LOCATION_TARGET, "target_false_alarm_rate_max": FALSE_ALARM_TARGET,
            "balanced_success_definition": "(localized_fire_rate + 1 - false_alarm_rate) / 2",
        },
        "experiments": experiments,
        "paired_experiment_differences": comparisons,
        "whole_image_yolo_reference": reference,
        "cache_coverage": {
            "positive_with_matching_whole_view_candidate": sum(c["full_iou"] >= match_iou for c in cache),
            "positive_with_matching_candidate_in_any_cached_view": sum(c["best_available_iou"] >= match_iou for c in cache),
        },
        "examples": [{
            "case": title, "image_id": row["image_id"], "final_outcome": row["outcome"],
            "submitted_iou": row["iou"], "full_iou": case["full_iou"],
            "best_cached_representative_iou": case["best_available_iou"], "crop_count": row["crop_count"],
        } for title, row, case in examples],
    }
    report["해석"] = interpretation(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures(experiments, reference, examples, dataset_root / data["images"], args.output_dir, seed)
    target = args.output_dir / f"test_comparison_seed{seed}.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(target)
    for entry in experiments:
        current = entry["test"]
        print(entry["experiment"], *(f"{100*current[field]:.4f}%" for field in (
            "localized_fire_rate","false_alarm_rate","balanced_success")),
            f"crops={current['mean_crop_count']:.4f}", entry["localization_failures"])
    print("Whole-image YOLO", reference)
    print("Review cases", report["examples"])


if __name__ == "__main__":
    main()
