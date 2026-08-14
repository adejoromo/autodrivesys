"""
Phase 5 — Week 10
Batch runner: executes N=250 scenarios from a list of prompts,
collects all CARLA logs, and saves a summary CSV.

ENVIRONMENT NOTE:
  This script bridges two Python environments:
    - Phases 1–4 (RAG + Generation + Validation) run in Python 3.12
    - CARLA execution runs in Python 3.8 (carla_env)

  Two execution modes:
    a) PIPELINE MODE (Python 3.12 env) — generates and validates scenarios,
       saves .scenic files, then delegates CARLA execution via subprocess:
         python -m phase5_carla.batch_runner --prompts data/batch_prompts.txt --n 250

    b) CARLA MODE (Python 3.8 carla_env) — executes a single .scenic file in CARLA:
         python -m phase5_carla.batch_runner --carla-only --scenic path/to/file.scenic

Usage (recommended — run from Python 3.12 env):
  python -m phase5_carla.batch_runner \
      --prompts data/batch_prompts.txt \
      --output  logs/carla \
      --n       250 \
      --carla-python /path/to/carla_env/bin/python
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import List

from loguru import logger
from tqdm import tqdm


def load_prompts(path: Path) -> List[str]:
    """Load prompts from file. Auto-generates if file is missing or too small."""
    if path.exists():
        prompts = [l.strip() for l in path.read_text().splitlines() if l.strip()]
        if prompts:
            logger.info(f"Loaded {len(prompts)} prompts from {path}")
            return prompts

    logger.warning(f"Prompt file not found or empty at {path} — auto-generating")
    from phase1_rag.prompt_generator import load_or_generate_prompts
    return load_or_generate_prompts(output_path=path, n=250, use_gpt=True)


def _run_carla_via_subprocess(
    scenic_file: Path,
    output_dir: Path,
    carla_python: str,
) -> dict:
    """
    Delegate a single CARLA execution to the Python 3.8 carla_env interpreter.
    Calls batch_runner in --carla-only mode and reads back the JSON log.
    """
    cmd = [
        carla_python, "-m", "phase5_carla.batch_runner",
        "--carla-only",
        "--scenic", str(scenic_file),
        "--output", str(output_dir),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            return {"carla_completed": False, "collision_event_flag": 0,
                    "error": proc.stderr[:300]}
        # Find the JSON log written by carla_executor
        log_files = list(output_dir.glob("scenario_*.json"))
        if log_files:
            return json.loads(log_files[-1].read_text())
        return {"carla_completed": False, "collision_event_flag": 0,
                "error": "no log file produced"}
    except subprocess.TimeoutExpired:
        return {"carla_completed": False, "collision_event_flag": 0,
                "error": "CARLA subprocess timed out"}
    except Exception as e:
        return {"carla_completed": False, "collision_event_flag": 0, "error": str(e)}


def run_batch(
    prompts: List[str],
    output_dir: Path,
    n: int = 250,
    carla_python: str = "python",
) -> Path:
    """
    For each prompt:
      1. Run full pipeline in Python 3.12 (RAG + Generate + Validate)
      2. Save validated .scenic file to disk
      3. Delegate CARLA execution to carla_python interpreter (Python 3.8 env)
      4. Append row to summary CSV

    Args:
        carla_python: Path to the Python 3.8 interpreter in carla_env.
                      Defaults to "python" (same env) for dry-run / testing.

    Returns path to the summary CSV file.
    """
    # Import pipeline here so module is importable in carla-only mode (3.8 env)
    from phase4_pipeline.pipeline import run_pipeline

    output_dir.mkdir(parents=True, exist_ok=True)
    scenic_dir = output_dir / "scenic_files"
    scenic_dir.mkdir(exist_ok=True)
    summary_path = output_dir / "batch_summary.csv"

    extended_prompts = [prompts[i % len(prompts)] for i in range(n)]

    fieldnames = [
        "index", "prompt", "pipeline_success", "generation_attempts",
        "validation_passed", "carla_completed", "collision_event_flag",
        "error",
    ]

    with open(summary_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for idx, prompt in enumerate(tqdm(extended_prompts, desc="Batch scenarios")):
            row: dict = {
                "index": idx,
                "prompt": prompt[:120],
                "pipeline_success": False,
                "generation_attempts": 0,
                "validation_passed": False,
                "carla_completed": False,
                "collision_event_flag": 0,
                "error": "",
            }

            try:
                # Step 1: Pipeline (Python 3.12)
                result = run_pipeline(prompt)
                row["pipeline_success"] = result.success
                row["generation_attempts"] = (
                    result.generation.attempts if result.generation else 0
                )
                row["validation_passed"] = (
                    result.validation.passed if result.validation else False
                )

                if not result.success:
                    row["error"] = result.failure_reason or "pipeline_failed"
                    writer.writerow(row)
                    continue

                # Step 2: Save scenic file for subprocess handoff
                scenic_file = scenic_dir / f"scenario_{idx:04d}.scenic"
                scenic_file.write_text(result.scenic_code)

                # Step 3: CARLA execution (Python 3.8 subprocess)
                carla_log_dir = output_dir / f"scenario_{idx:04d}"
                carla_data = _run_carla_via_subprocess(
                    scenic_file, carla_log_dir, carla_python
                )
                row["carla_completed"]       = carla_data.get("carla_completed", False)
                row["collision_event_flag"]  = carla_data.get("collision_event_flag", 0)
                if carla_data.get("error"):
                    row["error"] = carla_data["error"]

            except Exception as e:
                row["error"] = str(e)
                logger.error(f"Scenario {idx} crashed: {e}")

            writer.writerow(row)
            csvfile.flush()

    logger.success(f"Batch complete — summary saved to {summary_path}")
    return summary_path


def _carla_only_mode(scenic_path: str, output_dir: str) -> None:
    """
    Entry point when running inside the Python 3.8 carla_env.
    Executes a single .scenic file and writes the JSON log.
    """
    from phase5_carla.carla_executor import execute_scenario
    scenic_code = Path(scenic_path).read_text()
    log = execute_scenario(scenic_code, Path(output_dir))
    print(f"CEF={log.collision_event_flag} | completed={log.completed} | error={log.error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoDriveSys Batch Runner")
    parser.add_argument("--prompts",      help="Path to prompts .txt file")
    parser.add_argument("--output",       default="./logs/carla", help="Output directory")
    parser.add_argument("--n",            type=int, default=250, help="Number of scenarios")
    parser.add_argument("--carla-python", default="python",
                        help="Path to Python 3.8 interpreter in carla_env "
                             "(e.g. ./carla_env/bin/python)")
    # Carla-only mode — called by subprocess in Python 3.8 env
    parser.add_argument("--carla-only",   action="store_true",
                        help="Run a single CARLA execution (Python 3.8 carla_env only)")
    parser.add_argument("--scenic",       help="Path to .scenic file (--carla-only mode)")
    args = parser.parse_args()

    if args.carla_only:
        if not args.scenic:
            print("--scenic is required with --carla-only")
            sys.exit(1)
        _carla_only_mode(args.scenic, args.output)
    else:
        if not args.prompts:
            print("--prompts is required")
            sys.exit(1)
        prompts = load_prompts(Path(args.prompts))
        summary = run_batch(
            prompts,
            Path(args.output),
            n=args.n,
            carla_python=args.carla_python,
        )
        print(f"Summary CSV: {summary}")
