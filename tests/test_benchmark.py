from pathlib import Path

from frustration_es.config import load_config
from frustration_es.enhanced_sampling.benchmark import compare_strategies


def test_matched_budget_and_independent_campaigns(tmp_path, monkeypatch):
    import frustration_es.enhanced_sampling.benchmark as module

    config = load_config("configs/ala2_adaptive.yaml", require_inputs=False)
    config.output.directory = tmp_path / "benchmark"
    launches = []

    def capture(campaign, initial_runs):
        launches.append(campaign.model_copy(deep=True))
        campaign.output.directory.mkdir()
        assert initial_runs == [Path("initial")]
        return []

    monkeypatch.setattr(module, "run_campaign", capture)
    monkeypatch.setattr(module, "summarize_runs", lambda *args: None)
    compare_strategies(config, [Path("initial")], [11, 22])
    assert len(launches) == 8
    assert len({item.output.directory for item in launches}) == 8
    budgets = {
        item.simulation.production_steps
        * item.adaptive.rounds
        * item.adaptive.n_select
        * item.adaptive.children_per_parent
        for item in launches
    }
    assert len(budgets) == 1
    assert {item.simulation.seed for item in launches} == {11, 22}
