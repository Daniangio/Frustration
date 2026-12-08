"""Small paired micro-shooting campaigns; candidate generation remains frozen."""

import hashlib
import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from frustration_es.io import read_restart
from frustration_es.provenance import file_hash, versions, write_json
from frustration_es.simulation.probing import ProbeRunner

logger = logging.getLogger(__name__)


def load_candidates(directory, config, reference):
    protocol = json.loads((directory / "protocol.json").read_text())
    if file_hash(directory / "directions.parquet") != protocol["candidate_sha256"]:
        raise ValueError("candidate table changed after generation")
    if file_hash(reference / "density_peak_model.npz") != protocol["reference_model_sha256"]:
        raise ValueError("independent basin model changed")
    recorded = protocol["config"]
    if recorded["system"] != config.system.model_dump(mode="json"):
        raise ValueError("probe system/forcefield differs from the frozen candidate protocol")

    if (
        recorded["features"] != config.features.model_dump()
        or recorded["alignment"] != config.alignment.model_dump()
        or recorded["clustering"] != config.clustering.model_dump()
    ):
        raise ValueError("probe and candidate representations must match")
    manifest = json.loads((Path(protocol["campaign"]) / "reference_campaign.json").read_text())
    table = pd.read_parquet(directory / "directions.parquet")
    allowed = {str(Path(r).resolve()) for r in manifest["groups"]["validation"]}
    if not set(table.source_run).issubset(allowed):
        raise ValueError("probes may only read declared validation sources")
    with h5py.File(directory / "direction_candidates.h5") as h:
        vectors = h["directions"][:]
    for row in table.itertuples():
        if (
            hashlib.sha256(vectors[row.vector_index].astype("<f8").tobytes()).hexdigest()
            != row.direction_sha256
        ):
            raise ValueError("candidate vector checksum differs")
    return table, vectors, protocol


def balanced_anchors(table, maximum):
    selected = []
    groups = [
        g.drop_duplicates("source_frame").sort_values("source_frame")
        for _, g in table.groupby("source_run")
    ]
    for j, group in enumerate(groups):
        count = maximum // len(groups) + (j < maximum % len(groups))
        if count:
            selected.extend(
                (str(row.source_run), int(row.source_frame))
                for row in group.iloc[
                    np.unique(np.linspace(0, len(group) - 1, min(count, len(group)), dtype=int))
                ].itertuples()
            )
    return selected


def make_runner(run, config):
    with h5py.File(Path(run) / "features.h5") as h:
        reference, fitting, atoms, cluster = (
            h["reference"][:],
            h["alignment_atom_indices"][:],
            h["atom_indices"][:],
            h["clustering_atom_indices"][:],
        )
    return ProbeRunner(config, reference, fitting, atoms, cluster)


def response_metrics(features, direction, scale):
    delta = features - features[0]
    projection = delta @ direction
    radius = np.linalg.norm(delta, axis=1)
    attempted = []
    for c in (1, 2, 3):
        attempt = np.flatnonzero(np.abs(projection) > c * scale)
        returned = bool(len(attempt) and np.any(radius[attempt[0] + 1 :] < scale))
        attempted.append((bool(len(attempt)), returned))
    return {
        "radius_nm": float(radius[-1]),
        "projection_nm": float(projection[-1]),
        "max_projection_nm": float(np.max(np.abs(projection))),
        **{f"attempted_{i + 1}sigma": v[0] for i, v in enumerate(attempted)},
        **{f"failed_{i + 1}sigma": v[1] for i, v in enumerate(attempted)},
    }


def save_shot(storage, key, result):
    group = storage.create_group(key)
    for name in (
        "features",
        "clustering_features",
        "time_ps",
        "potential_energy",
        "effective_delta_v",
    ):
        group.create_dataset(name, data=result[name], compression="gzip")
    for name in ("actual_delta_ke_kj_mol", "impulse_ke_kj_mol", "max_constraint_projection_error"):
        group.attrs[name] = result[name]


def run_probe_campaign(directory, reference, config, output):
    settings = config.directional.probe
    if not config.directional.enabled or not settings.enabled:
        raise ValueError("directional probes are disabled; explicitly enable them in YAML")
    table, vectors, protocol = load_candidates(directory, config, reference)
    anchors = balanced_anchors(table, settings.max_configurations)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "kind": "paired_directional_interventions",
        "source_directions": str(directory.resolve()),
        "candidate_sha256": protocol["candidate_sha256"],
        "config": config.model_dump(mode="json"),
        "anchors": anchors,
        "completed_pairs": 0,
        "excluded_test_runs": protocol["excluded_test_runs"],
        "software": versions(),
        "noise": "same complete Context checkpoint for +, -, and no-probe within a replicate",
        "energy_convention": (
            "same actual total kinetic increase; asymmetric signed impulse magnitudes"
            if settings.energy_mode == "matched_total_energy"
            else "matched 1/2 sum(m*dv^2); signed total kinetic changes include m*v*dv and are recorded"
        ),
        "thermodynamics": "interventions; raw populations are not equilibrium estimates",
    }
    write_json(output / "probe_manifest.json", manifest)
    runner = make_runner(anchors[0][0], config)
    results = []
    started = time.perf_counter()
    try:
        with h5py.File(output / "probe_trajectories.h5", "x") as storage:
            for anchor_number, (run, frame) in enumerate(anchors):
                candidates = table[(table.source_run == run) & (table.source_frame == frame)]
                state = read_restart(Path(run) / "trajectory.h5", frame)
                for replicate in range(settings.n_replicates):
                    seed = (
                        int(
                            np.random.SeedSequence(
                                [config.directional.seed, anchor_number, replicate]
                            ).generate_state(1)[0]
                            % (2**31 - 1)
                        )
                        or 1
                    )
                    runner.start(state, seed)
                    control = runner.run(
                        np.zeros_like(runner.positions),
                        0,
                        settings.horizon_ps,
                        settings.sample_interval_ps,
                    )
                    control_key = f"anchor_{anchor_number:03d}/rep_{replicate:03d}/no_probe"
                    save_shot(storage, control_key, control)
                    for row in candidates.itertuples():
                        direction = vectors[row.vector_index]
                        scale = max(row.fluctuation_scale_nm, 1e-12)
                        for energy_index, energy in enumerate(settings.kinetic_energies_kj_mol):
                            plus, minus = runner.run_pair(
                                direction,
                                energy,
                                settings.horizon_ps,
                                settings.sample_interval_ps,
                                energy_mode=settings.energy_mode,
                            )
                            plus_key = f"anchor_{anchor_number:03d}/rep_{replicate:03d}/{row.candidate_id}/energy_{energy_index}/plus"
                            minus_key = plus_key.rsplit("/", 1)[0] + "/minus"
                            save_shot(storage, plus_key, plus)
                            save_shot(storage, minus_key, minus)
                            a, b = (
                                response_metrics(plus["features"], direction, scale),
                                response_metrics(minus["features"], direction, scale),
                            )
                            no = response_metrics(control["features"], direction, scale)
                            results.append(
                                {
                                    "candidate_id": row.candidate_id,
                                    "generator": row.generator,
                                    "source_run": run,
                                    "source_frame": frame,
                                    "replicate": replicate,
                                    "seed_plus": seed,
                                    "seed_minus": seed,
                                    "energy_kj_mol": energy,
                                    "energy_mode": settings.energy_mode,
                                    "passive_score": row.passive_score,
                                    "plus_key": plus_key,
                                    "minus_key": minus_key,
                                    "control_key": control_key,
                                    "plus_radius_nm": a["radius_nm"],
                                    "minus_radius_nm": b["radius_nm"],
                                    "radius_asymmetry_nm": 0.5 * (a["radius_nm"] - b["radius_nm"]),
                                    "signed_projection_asymmetry_nm": 0.5
                                    * (a["projection_nm"] - b["projection_nm"]),
                                    "outward_projection_asymmetry_nm": a["projection_nm"]
                                    + b["projection_nm"],
                                    "plus_vs_control_radius_nm": a["radius_nm"] - no["radius_nm"],
                                    "minus_vs_control_radius_nm": b["radius_nm"] - no["radius_nm"],
                                    "plus_actual_delta_ke_kj_mol": plus["actual_delta_ke_kj_mol"],
                                    "minus_actual_delta_ke_kj_mol": minus["actual_delta_ke_kj_mol"],
                                    "plus_impulse_ke_kj_mol": plus["impulse_ke_kj_mol"],
                                    "minus_impulse_ke_kj_mol": minus["impulse_ke_kj_mol"],
                                    **{f"plus_{k}": v for k, v in a.items() if "sigma" in k},
                                    **{f"minus_{k}": v for k, v in b.items() if "sigma" in k},
                                }
                            )
                            manifest["completed_pairs"] += 1
                logger.info(
                    "Completed probes for anchor %d/%d (%s, frame %d)",
                    anchor_number + 1,
                    len(anchors),
                    Path(run).name,
                    frame,
                )
                pd.DataFrame(results).to_parquet(output / "probe_results.parquet", index=False)
                storage.flush()
                write_json(output / "probe_manifest.json", manifest)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["simulated_time_ps"] = settings.horizon_ps * (
            2 * manifest["completed_pairs"] + len(anchors) * settings.n_replicates
        )
        write_json(output / "probe_manifest.json", manifest)
    from frustration_es.analysis.directional_enrichment import summarize_probes
    from frustration_es.plotting.directional import plot_probe_timecourse, plot_probes

    summarize_probes(pd.DataFrame(results), config.directional, output)
    plot_probes(pd.DataFrame(results), output)
    plot_probe_timecourse(output)
    return output
