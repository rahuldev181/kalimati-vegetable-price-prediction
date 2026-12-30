"""Pipeline runner: preprocessing → training → charts.

    python code/run_all.py
    python code/run_all.py --only preprocess
    python code/run_all.py --only train
    python code/run_all.py --only charts
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import banner, substep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="all", help="all | preprocess | train | charts")
    args = parser.parse_args()
    step = args.only

    banner("BAZAARBHAU PIPELINE RUNNER")

    if step in ("all", "preprocess"):
        import preprocessing

        preprocessing.main()
    if step in ("all", "train"):
        import train_models

        train_models.main()
    if step in ("all", "charts"):
        import charts

        charts.main()

    banner("PIPELINE COMPLETE")
    substep("outputs/preprocessing/*.xlsx")
    substep("outputs/product_a_five_vegetables/five_vegetables_model.pkl")
    substep("outputs/product_a_five_vegetables/five_vegetables_results.xlsx")
    substep("outputs/product_b_kvpi/kvpi_model.pkl")
    substep("outputs/product_b_kvpi/kvpi_results.xlsx")
    substep("outputs/models/*.json")
    substep("outputs/reports/*.md")
    substep("outputs/presentation_charts/*.png")


if __name__ == "__main__":
    main()
