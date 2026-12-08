"""Independent phase-space shooting; high-dimensional ADP basin labels only here."""

import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from frustration_es.analysis.committor_validation import first_hit, shooting_statistics
from frustration_es.clustering import DensityPeakModel
from frustration_es.directional.probes import (
    balanced_anchors,
    load_candidates,
    make_runner,
    response_metrics,
    save_shot,
)
from frustration_es.io import read_restart
from frustration_es.provenance import versions, write_json

logger = logging.getLogger(__name__)


def run_oracle_campaign(directory, reference, config, output):
    settings = config.directional.oracle
    if not config.directional.enabled or not settings.enabled:
        raise ValueError("oracle shooting is disabled; explicitly enable it in YAML")
    table, vectors, protocol = load_candidates(directory, config, reference)
    model = DensityPeakModel.load(reference / "density_peak_model.npz")
    if (
        max(settings.basin_a + settings.basin_b) >= model.n_clusters
        or min(settings.basin_a + settings.basin_b) < 0
    ):
        raise ValueError("oracle basins lie outside the frozen ADP model")
    metadata = json.loads((reference / "density_peak_model.json").read_text())
    # EVALUATION selection occurs after candidates are frozen. It is not a claim
    # of target-free frame allocation. No angle geometry defines these basins.
    lookup = {}
    for i, run in enumerate(metadata["fit_runs"] + metadata["validation_runs"]):
        if run in set(table.source_run):
            lookup[run] = pd.read_parquet(
                reference / f"basin_frames_{i:03d}.parquet"
            ).state.to_numpy()
    eligible = table[
        [
            int(lookup[r.source_run][r.source_frame]) not in settings.basin_a + settings.basin_b
            for r in table.itertuples()
        ]
    ]
    anchors = balanced_anchors(eligible, settings.max_configurations) if len(eligible) else []
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "kind": "phase_space_committor_evaluation",
        "definition": "q_v(x,v +/- dv): fixed stored phase-space point; independent Langevin noise shots",
        "source_directions": str(directory.resolve()),
        "candidate_sha256": protocol["candidate_sha256"],
        "config": config.model_dump(mode="json"),
        "anchors": anchors,
        "software": versions(),
        "selection": "evaluation-only ADP interior anchors after candidate freezing",
        "excluded_test_runs": protocol["excluded_test_runs"],
        "completed_shots": 0,
        "integrated_shooting_time_ps": 0.0,
        "integrated_response_time_ps": 0.0,
        "censoring": "no-hit trajectories bound q; never counted as A or omitted",
        "stopping": "stop at first ADP hit checked at the saved-frame interval",
        "independence": "target-free short responses use different seeds from all oracle shots",
    }
    write_json(output / "oracle_manifest.json", manifest)
    if not anchors:
        manifest.update(
            status="unavailable",
            reason="No frozen validation anchors lie outside both configured basins.",
        )
        write_json(output / "oracle_manifest.json", manifest)
        return output
    runner = make_runner(anchors[0][0], config)
    rows, shots = [], []
    started = time.perf_counter()
    try:
        with h5py.File(output / "oracle_trajectories.h5", "x") as storage:
            for anchor_number, (run, frame) in enumerate(anchors):
                candidates = table[(table.source_run == run) & (table.source_frame == frame)]
                ranked = candidates.sort_values("passive_score", ascending=False)
                proposals = ranked[ranked.generator != "random"].head(
                    settings.directions_per_configuration - 1
                )
                random = ranked[ranked.generator == "random"].head(
                    settings.directions_per_configuration - len(proposals)
                )
                selected = pd.concat([proposals, random])
                if not len(proposals) or not len(random):
                    raise ValueError("oracle needs target-free proposals and random controls")
                state = read_restart(Path(run) / "trajectory.h5", frame)
                # Independent target-free response, with its own no-probe baseline.
                probe_seed = (
                    int(
                        np.random.SeedSequence(
                            [config.directional.seed, 8701, anchor_number]
                        ).generate_state(1)[0]
                        % (2**31 - 1)
                    )
                    or 1
                )
                runner.start(state, probe_seed)
                control = runner.run(
                    np.zeros_like(runner.positions),
                    0,
                    config.directional.probe.horizon_ps,
                    config.directional.probe.sample_interval_ps,
                )
                save_shot(storage, f"anchor_{anchor_number}/independent_control", control)
                manifest["integrated_response_time_ps"] += float(control["time_ps"][-1])
                response = {}
                for row in selected.itertuples():
                    direction = vectors[row.vector_index]
                    plus, minus = runner.run_pair(
                        direction,
                        settings.kinetic_energy_kj_mol,
                        config.directional.probe.horizon_ps,
                        config.directional.probe.sample_interval_ps,
                        energy_mode=settings.energy_mode,
                    )
                    a, b = (
                        response_metrics(plus["features"], direction, row.fluctuation_scale_nm),
                        response_metrics(minus["features"], direction, row.fluctuation_scale_nm),
                    )
                    manifest["integrated_response_time_ps"] += float(
                        plus["time_ps"][-1] + minus["time_ps"][-1]
                    )
                    response[row.candidate_id] = {
                        "radius_asymmetry_nm": 0.5 * (a["radius_nm"] - b["radius_nm"]),
                        "projection_asymmetry_nm": 0.5 * (a["projection_nm"] - b["projection_nm"]),
                    }
                    save_shot(
                        storage,
                        f"anchor_{anchor_number}/independent_probe/{row.candidate_id}/plus",
                        plus,
                    )
                    save_shot(
                        storage,
                        f"anchor_{anchor_number}/independent_probe/{row.candidate_id}/minus",
                        minus,
                    )
                outcomes = {row.candidate_id: {1: [], -1: []} for row in selected.itertuples()}
                for shot in range(settings.n_shots):
                    seed = (
                        int(
                            np.random.SeedSequence(
                                [config.directional.seed, 9409, anchor_number, shot]
                            ).generate_state(1)[0]
                            % (2**31 - 1)
                        )
                        or 1
                    )
                    runner.start(state, seed)
                    for row in selected.itertuples():
                        plus, minus = runner.run_pair(
                            vectors[row.vector_index],
                            settings.kinetic_energy_kj_mol,
                            settings.max_time_ps,
                            config.directional.probe.sample_interval_ps,
                            energy_mode=settings.energy_mode,
                            stop_when=lambda z: (
                                int(model.predict(np.asarray(z)[None])[0])
                                in settings.basin_a + settings.basin_b
                            ),
                        )
                        for sign, result in ((1, plus), (-1, minus)):
                            labels = model.predict(result["clustering_features"])
                            category, hit = first_hit(labels, settings.basin_a, settings.basin_b)
                            outcomes[row.candidate_id][sign].append(category)
                            key = (
                                f"anchor_{anchor_number}/shot_{shot}/{row.candidate_id}/sign_{sign}"
                            )
                            save_shot(storage, key, result)
                            shots.append(
                                {
                                    "candidate_id": row.candidate_id,
                                    "source_run": run,
                                    "source_frame": frame,
                                    "shot": shot,
                                    "sign": sign,
                                    "seed": seed,
                                    "outcome": category,
                                    "first_hit_ps": float(result["time_ps"][hit])
                                    if hit is not None
                                    else None,
                                    "actual_delta_ke_kj_mol": result["actual_delta_ke_kj_mol"],
                                    "impulse_ke_kj_mol": result["impulse_ke_kj_mol"],
                                    "storage_key": key,
                                }
                            )
                            manifest["completed_shots"] += 1
                            manifest["integrated_shooting_time_ps"] += float(result["time_ps"][-1])
                for row in selected.itertuples():
                    plus = shooting_statistics(outcomes[row.candidate_id][1])
                    minus = shooting_statistics(outcomes[row.candidate_id][-1])
                    point = (
                        plus["q_estimate"] - minus["q_estimate"]
                        if plus["q_estimate"] is not None and minus["q_estimate"] is not None
                        else None
                    )
                    rows.append(
                        {
                            "candidate_id": row.candidate_id,
                            "source_run": run,
                            "source_frame": frame,
                            "generator": row.generator,
                            "passive_score": row.passive_score,
                            "energy_kj_mol": settings.kinetic_energy_kj_mol,
                            "energy_mode": settings.energy_mode,
                            "delta_q": point,
                            "delta_q_lower": plus["q_lower"] - minus["q_upper"],
                            "delta_q_upper": plus["q_upper"] - minus["q_lower"],
                            **response[row.candidate_id],
                            **{
                                f"plus_{k}": json.dumps(v) if isinstance(v, list) else v
                                for k, v in plus.items()
                            },
                            **{
                                f"minus_{k}": json.dumps(v) if isinstance(v, list) else v
                                for k, v in minus.items()
                            },
                        }
                    )
                pd.DataFrame(rows).to_parquet(output / "oracle_committor.parquet", index=False)
                pd.DataFrame(shots).to_parquet(output / "oracle_shots.parquet", index=False)
                storage.flush()
                write_json(output / "oracle_manifest.json", manifest)
                logger.info(
                    "Completed independent shooting for oracle anchor %d/%d",
                    anchor_number + 1,
                    len(anchors),
                )
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["simulated_time_ps"] = (
            manifest["integrated_shooting_time_ps"] + manifest["integrated_response_time_ps"]
        )
        write_json(output / "oracle_manifest.json", manifest)
    from frustration_es.analysis.directional_enrichment import summarize_oracle

    summarize_oracle(pd.DataFrame(rows), config.directional, output)
    return output
