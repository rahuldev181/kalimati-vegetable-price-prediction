"""Run maintained pipelines using the current Python environment."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "index": "code/kvpi/train_all_item_index.py",
    "vegetables": "code/vegetable/train_models_single.py",
    "preprocess": "code/vegetable/preprocess_data.py",
    "forecast": "code/vegetable/generate_forecast_and_report.py",
    "charts": "code/plot_results.py",
    "test": "code/vegetable/test_pipeline.py",
}
def run_stage(stage):
    logs = ROOT / "outputs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{stage}.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen([sys.executable, "-B", "-u", str(ROOT / STAGES[stage])],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = proc.wait()
    if code:
        raise SystemExit(f"{stage} failed with exit code {code}; see {logs / (stage + '.log')}")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "train", *STAGES], default="all")
    args = parser.parse_args()
    stages = (["preprocess", "index", "vegetables", "charts", "test"] if args.only == "all"
              else ["index", "vegetables"] if args.only == "train" else [args.only])
    for stage in stages:
        print(f"Running {stage}", flush=True)
        run_stage(stage)
if __name__ == "__main__":
    main()

