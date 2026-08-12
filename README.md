# AutoDriveSys — API + RAG + Retry Loop Pipeline

Autonomous Driving Scenario Generator using Claude 3.5 Sonnet, RAG over traffic law documents,
a 3-layer static validator, CARLA simulation, and WSTI statistical reporting.

## Project Structure

```
autodrivesys/
├── phase1_rag/          # Knowledge Engineering & RAG Setup
├── phase2_generator/    # API Generator & Retry Loop
├── phase3_validator/    # 3-Layer Static Validator
├── phase4_pipeline/     # Pipeline Integration & MLflow Logging
├── phase5_carla/        # CARLA Integration & Simulation
├── phase6_reporting/    # WSTI Calculation & Statistical Reporting
├── data/                # Raw regulatory docs, few-shot examples, DB
├── logs/                # MLflow artifacts, CARLA execution logs
└── tests/               # Unit tests per phase
```

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in API keys
python phase4_pipeline/pipeline.py --prompt "Generate a red-light violation scenario"
```

## Phase Overview

| Phase | Weeks | Focus |
|-------|-------|-------|
| 1 | 1–2   | RAG setup — embed traffic laws into ChromaDB |
| 2 | 3–4   | Claude API generator + retry loop |
| 3 | 5–7   | Syntax / Physics / Rules validator |
| 4 | 8     | Full pipeline integration + MLflow |
| 5 | 9–10  | CARLA simulation (GPU cloud) |
| 6 | 11–12 | WSTI scoring + statistical reporting |
