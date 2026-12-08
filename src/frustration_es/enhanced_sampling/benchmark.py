"""Matched integration-budget campaigns; validation still requires independent repeats."""

from frustration_es.analysis.benchmark import summarize_runs
from frustration_es.enhanced_sampling.controller import run_campaign
from frustration_es.provenance import write_json


def compare_strategies(config, initial_runs, seeds):
    root = config.output.directory
    root.mkdir(parents=True, exist_ok=False)
    settings = config.adaptive
    budget = (
        settings.rounds
        * settings.n_select
        * settings.children_per_parent
        * config.simulation.production_steps
    )
    write_json(
        root / "benchmark_plan.json",
        {
            "seeds": seeds,
            "strategies": ["random", "novelty", "frustration", "frustration_diversity"],
            "production_steps_per_campaign": budget,
            "common_initial_runs": list(map(str, initial_runs)),
            "warning": "Shared initialization cost must be included equally in every strategy.",
        },
    )
    for seed in seeds:
        for strategy in ("random", "novelty", "frustration", "frustration_diversity"):
            campaign = config.model_copy(deep=True)
            campaign.simulation.seed = seed
            campaign.adaptive.strategy = strategy
            campaign.output.directory = root / f"{strategy}_seed_{seed}"
            runs = run_campaign(campaign, initial_runs)
            summarize_runs(runs, campaign.output.directory / "cost_summary.json")
