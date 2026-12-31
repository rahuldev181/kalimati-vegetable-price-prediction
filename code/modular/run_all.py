"""Compatibility entry point for the consolidated project runner."""
from pathlib import Path
import argparse
import subprocess
import sys
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--only",choices=["all","preprocess","train","charts"],default="all")
    args=parser.parse_args()
    stage={"train":"train"}.get(args.only,args.only)
    runner=Path(__file__).resolve().parents[1]/"run_all.py"
    subprocess.run([sys.executable,"-B",str(runner),"--only",stage],check=True)

