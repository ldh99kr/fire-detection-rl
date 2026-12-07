"""Re-evaluate the four supplied policies and generate a comparison."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results" / "full"


def main():
    validation = RESULTS / "validation_comparison_seed27.json"
    selected = json.loads(validation.read_text(encoding="utf-8"))["experiments"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = PROJECT / "reproductions" / f"seed27-{timestamp}"
    output_dir.mkdir(parents=True)
    log_path = output_dir / "test-sweep.log"
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        for entry in selected:
            checkpoint = entry["checkpoint"]
            print(f"Testing {entry['experiment']}", flush=True)
            command = [sys.executable, "scripts/test.py", "--checkpoint", checkpoint]
            with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                status = process.wait()
            if status:
                raise SystemExit(status)
        log.write("All four full test evaluations completed.\n")
    subprocess.run([sys.executable, "scripts/analyze_test.py", "--validation", str(validation),
                    "--test-log", str(log_path), "--output-dir", str(output_dir)], cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
