"""Cost accounting deliberately separates adaptive allocation from equilibrium inference."""

import json
from pathlib import Path

from frustration_es.provenance import write_json


def summarize_runs(runs, output: Path):
    rows = []
    for run in map(Path, runs):
        metrics = json.loads((run / "metrics.json").read_text())
        reference = run / "reference_metrics.json"
        rows.append(
            {
                "run": str(run),
                **metrics,
                "reference": json.loads(reference.read_text()) if reference.exists() else None,
            }
        )
        analysis = run / "analysis_metrics.json"
        rows[-1]["analysis_wall_seconds"] = (
            json.loads(analysis.read_text())["wall_seconds"] if analysis.exists() else None
        )
    write_json(
        output,
        {
            "runs": rows,
            "total_production_steps": sum(row["production_steps"] for row in rows),
            "total_production_time_ps": sum(row["production_time_ps"] for row in rows),
            "total_device_hours": sum(row["device_hours"] for row in rows),
            "device_kinds": sorted({row["device_kind"] for row in rows}),
            "analysis_wall_seconds": sum(row["analysis_wall_seconds"] or 0 for row in rows),
            "limitations": [
                "Adaptive samples are not equilibrium weighted.",
                "Transition counts are not independent transition rates.",
                "Force evaluations and model-training costs require separate instrumentation.",
            ],
        },
    )
