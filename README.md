# Field Survey QA

Validates field-surveyed asset points (for example utility poles) against a
reference GIS layer and returns a data-quality report.

> Work in progress. See [PLAN.md](PLAN.md) for the roadmap. The full README
> arrives in Stage 7.

## Current status: Stage 1 (QA engine)

```bash
cd api
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python ../scripts/generate_sample.py --seed 42
```

All sample data is synthetic. License: MIT.
