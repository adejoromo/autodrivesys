"""
AutoDriveSys — Master Pipeline Runner
Runs all 6 phases in sequence and shows live progress.

Each phase can also be run independently:
  python -m phase1_rag.ingest
  python -m phase2_generator.retry_loop "your prompt"
  python -m phase3_validator.test_validator
  python -m phase4_pipeline.pipeline --prompt "your prompt"
  python -m phase5_carla.batch_runner --prompts data/batch_prompts.txt --n 250
  python -m phase6_reporting.report_generator --rag logs/carla/batch_summary.csv ...

Usage:
  python run.py                    # run all phases
  python run.py --phase 1          # run a single phase
  python run.py --phase 1 --phase 2  # run specific phases
  python run.py --skip-carla       # skip Phase 5 (no GPU available)
  python run.py --status           # show phase completion status only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# State file — persists which phases have completed
# ---------------------------------------------------------------------------
STATE_FILE = Path(".pipeline_state.json")


@dataclass
class PhaseState:
    number:     int
    name:       str
    status:     str = "PENDING"   # PENDING | RUNNING | COMPLETE | FAILED | SKIPPED
    started_at: Optional[str] = None
    ended_at:   Optional[str] = None
    duration_s: float = 0.0
    message:    str = ""


def _load_state() -> Dict[int, PhaseState]:
    if STATE_FILE.exists():
        try:
            raw = json.loads(STATE_FILE.read_text())
            return {
                int(k): PhaseState(**v)
                for k, v in raw.items()
            }
        except Exception:
            pass
    return _fresh_state()


def _fresh_state() -> Dict[int, PhaseState]:
    return {
        1: PhaseState(1, "Knowledge Engineering & RAG Setup"),
        2: PhaseState(2, "API Generator & Retry Loop"),
        3: PhaseState(3, "3-Layer Static Validator"),
        4: PhaseState(4, "Pipeline Integration & MLflow Logging"),
        5: PhaseState(5, "CARLA Integration & Simulation"),
        6: PhaseState(6, "WSTI Calculation & Statistical Reporting"),
    }


def _save_state(state: Dict[int, PhaseState]) -> None:
    STATE_FILE.write_text(
        json.dumps(
            {k: vars(v) for k, v in state.items()},
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# Terminal colours
# ---------------------------------------------------------------------------
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_RED    = "\033[91m"
_CYAN   = "\033[96m"
_BOLD   = "\033[1m"
_RESET  = "\033[0m"


def _colour(text: str, colour: str) -> str:
    return f"{colour}{text}{_RESET}"


def _status_icon(status: str) -> str:
    return {
        "COMPLETE": _colour("✓ COMPLETE", _GREEN),
        "RUNNING":  _colour("⟳ RUNNING",  _CYAN),
        "FAILED":   _colour("✗ FAILED",   _RED),
        "SKIPPED":  _colour("⊘ SKIPPED",  _YELLOW),
        "PENDING":  _colour("○ PENDING",  _YELLOW),
    }.get(status, status)


# ---------------------------------------------------------------------------
# Progress dashboard
# ---------------------------------------------------------------------------

def print_dashboard(state: Dict[int, PhaseState], clear: bool = False) -> None:
    if clear:
        # Move cursor up 10 lines to overwrite previous dashboard
        print("\033[10A\033[J", end="")

    print(_colour("=" * 60, _BOLD))
    print(_colour("  AutoDriveSys Pipeline Progress", _BOLD))
    print(_colour("=" * 60, _BOLD))
    for num, phase in state.items():
        icon = _status_icon(phase.status)
        dur  = f"  ({phase.duration_s:.1f}s)" if phase.duration_s else ""
        msg  = f"  — {phase.message}" if phase.message else ""
        print(f"  Phase {num}: {phase.name}")
        print(f"          {icon}{dur}{msg}")
    print(_colour("=" * 60, _BOLD))
    print()


# ---------------------------------------------------------------------------
# Phase runners — each calls the phase's own entry point
# ---------------------------------------------------------------------------

def _run_cmd(cmd: List[str], phase_num: int, state: Dict[int, PhaseState]) -> bool:
    """Run a subprocess, stream output live, update state."""
    phase = state[phase_num]
    phase.status     = "RUNNING"
    phase.started_at = datetime.now().isoformat()
    _save_state(state)
    print_dashboard(state)

    start = time.time()
    print(_colour(f"\n--- Phase {phase_num} output ---", _CYAN))

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
        success = proc.returncode == 0
    except Exception as e:
        print(f"Error launching phase {phase_num}: {e}")
        success = False

    phase.duration_s = round(time.time() - start, 1)
    phase.ended_at   = datetime.now().isoformat()
    phase.status     = "COMPLETE" if success else "FAILED"
    phase.message    = f"exit code {proc.returncode}" if not success else ""
    _save_state(state)

    print(_colour(f"\n--- Phase {phase_num} {'COMPLETE' if success else 'FAILED'} ---\n", _GREEN if success else _RED))
    print_dashboard(state)
    return success


def run_phase1(state: Dict[int, PhaseState]) -> bool:
    """Phase 1: Ingest documents → SQLite + ChromaDB + few-shot examples."""
    return _run_cmd(
        [sys.executable, "-m", "phase1_rag.ingest", "--skip-nuscenes"],
        1, state,
    )


def run_phase2(state: Dict[int, PhaseState]) -> bool:
    """Phase 2: Test generator with one prompt end-to-end."""
    return _run_cmd(
        [sys.executable, "-m", "phase2_generator.retry_loop",
         "Ego vehicle approaches a red traffic light at an urban intersection and stops correctly"],
        2, state,
    )


def run_phase3(state: Dict[int, PhaseState]) -> bool:
    """Phase 3: Run full validator test suite (30 scenarios)."""
    return _run_cmd(
        [sys.executable, "-m", "phase3_validator.test_validator"],
        3, state,
    )


def run_phase4(state: Dict[int, PhaseState]) -> bool:
    """Phase 4: Run pipeline end-to-end with MLflow logging."""
    return _run_cmd(
        [sys.executable, "-m", "phase4_pipeline.pipeline",
         "--prompt",
         "Ego vehicle approaches a red traffic light at an urban intersection and stops correctly"],
        4, state,
    )


def run_phase5(state: Dict[int, PhaseState], n: int = 5) -> bool:
    """Phase 5: CARLA batch run (small n for local test; full 250 on GPU)."""
    return _run_cmd(
        [sys.executable, "-m", "phase5_carla.batch_runner",
         "--prompts", "data/batch_prompts.txt",
         "--n", str(n),
         "--output", "logs/carla"],
        5, state,
    )


def run_phase6(state: Dict[int, PhaseState]) -> bool:
    """Phase 6: WSTI + statistical report."""
    rag_csv      = "logs/carla/batch_summary.csv"
    baseline_csv = "logs/carla/batch_summary.csv"   # placeholder until baseline run exists
    return _run_cmd(
        [sys.executable, "-m", "phase6_reporting.report_generator",
         "--rag",      rag_csv,
         "--baseline", baseline_csv,
         "--output",   "logs/report"],
        6, state,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

PHASE_RUNNERS = {
    1: run_phase1,
    2: run_phase2,
    3: run_phase3,
    4: run_phase4,
    5: run_phase5,
    6: run_phase6,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AutoDriveSys Master Pipeline Runner"
    )
    parser.add_argument("--phase",      type=int, action="append",
                        help="Run specific phase(s) only (repeatable)")
    parser.add_argument("--skip-carla", action="store_true",
                        help="Skip Phase 5 (CARLA simulation)")
    parser.add_argument("--status",     action="store_true",
                        help="Show phase completion status and exit")
    parser.add_argument("--reset",      action="store_true",
                        help="Reset all phase states to PENDING")
    parser.add_argument("--n-carla",    type=int, default=5,
                        help="Number of CARLA scenarios for Phase 5 (default 5 for local test)")
    args = parser.parse_args()

    # Load or reset state
    state = _fresh_state() if args.reset else _load_state()

    if args.reset:
        _save_state(state)
        print("Pipeline state reset.")

    # Status-only mode
    if args.status:
        print_dashboard(state)
        return

    # Determine which phases to run
    if args.phase:
        phases_to_run = sorted(set(args.phase))
    else:
        phases_to_run = [1, 2, 3, 4, 5, 6]

    if args.skip_carla and 5 in phases_to_run:
        phases_to_run.remove(5)
        state[5].status  = "SKIPPED"
        state[5].message = "GPU not available"
        _save_state(state)

    print_dashboard(state)
    print(_colour(f"Running phases: {phases_to_run}\n", _CYAN))

    for phase_num in phases_to_run:
        # Skip already-completed phases unless explicitly targeted
        if state[phase_num].status == "COMPLETE" and not args.phase:
            print(_colour(f"Phase {phase_num} already COMPLETE — skipping", _GREEN))
            continue

        runner = PHASE_RUNNERS.get(phase_num)
        if not runner:
            print(f"No runner for phase {phase_num}")
            continue

        # Special case: pass n_carla to phase 5
        if phase_num == 5:
            success = run_phase5(state, n=args.n_carla)
        else:
            success = runner(state)

        if not success:
            print(_colour(
                f"\nPhase {phase_num} FAILED. "
                f"Fix the error above then re-run: python run.py --phase {phase_num}",
                _RED
            ))
            print_dashboard(state)
            sys.exit(1)

    print_dashboard(state)
    completed = sum(1 for p in state.values() if p.status == "COMPLETE")
    total     = len([p for p in phases_to_run if state[p].status != "SKIPPED"])
    print(_colour(f"Pipeline finished: {completed} phase(s) complete.", _GREEN))


if __name__ == "__main__":
    main()
