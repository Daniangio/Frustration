"""Thin argparse commands; scientific work lives in reusable service modules."""

import argparse
import importlib.util
import logging
from pathlib import Path

from frustration_es.config import load_config

logger = logging.getLogger(__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frustration-guided sampling research workflows")
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Report OpenMM platform/plugin availability")
    physical = commands.add_parser(
        "physical", help="Check stored temperature, energy and density; export time-series plots"
    )
    physical.add_argument("--run", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Solvate capped Ala2 in explicit TIP3P-FB water")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--solute", type=Path, default=Path("data/inputs/alanine-dipeptide.pdb"))
    prepare.add_argument("--padding-nm", type=float, default=1.2)
    for name, help_text in {
        "simulate": "Minimize, equilibrate, run unbiased MD and save provenance",
        "analyze": "Extract invariant features and write frustration labels",
        "reference": "Build high-dimensional density-peak basin kinetic diagnostics",
        "plot": "Generate diagnostic PNG figures",
        "experiment": "Run simulation, labels, independent reference and plotting",
        "campaign": "Launch an adaptive campaign from completed trajectories",
    }.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, required=True)
        if name in {"simulate", "experiment"}:
            command.add_argument("--seed", type=int)
            command.add_argument("--output", type=Path)
        if name == "simulate":
            command.add_argument("--checkpoint", type=Path)
        if name == "campaign":
            command.add_argument("--initial-runs", type=Path, nargs="+", required=True)
    benchmark = commands.add_parser("benchmark", help="Aggregate completed-run cost/provenance")
    benchmark.add_argument("--runs", type=Path, nargs="+", required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare", help="Launch repeated matched-step adaptive controls")
    compare.add_argument("--config", type=Path, required=True)
    compare.add_argument("--initial-runs", type=Path, nargs="+", required=True)
    compare.add_argument("--seeds", type=int, nargs="+", required=True)
    replicas = commands.add_parser(
        "reference-campaign", help="Independent unbiased replicas with held-out test seeds"
    )
    replicas.add_argument("--config", type=Path, required=True)
    replicas.add_argument("--discovery-seeds", type=int, nargs="+", required=True)
    replicas.add_argument("--validation-seeds", type=int, nargs="+", required=True)
    replicas.add_argument("--test-seeds", type=int, nargs="+", required=True)
    augment = commands.add_parser(
        "augment-reference",
        help="Add independent discovery/validation replicas to a completed campaign",
    )
    augment.add_argument("--campaign", type=Path, required=True)
    augment.add_argument("--discovery-seeds", type=int, nargs="*", default=[])
    augment.add_argument("--validation-seeds", type=int, nargs="*", default=[])
    assess = commands.add_parser(
        "assess", help="Independent exploratory screen; held-out test data excluded"
    )
    assess.add_argument("--campaign", type=Path, required=True)
    assess.add_argument("--output", type=Path, required=True)
    kinetics = commands.add_parser(
        "validate-kinetics",
        help="Discovery-only density cores, validation CK tests and geometry-conditioned null controls",
    )
    kinetics.add_argument("--campaign", type=Path, required=True)
    kinetics.add_argument("--output", type=Path, required=True)
    for name in ("directional", "probe-directions", "oracle-directions"):
        command = commands.add_parser(
            name,
            help={
                "directional": "Generate frozen target-free directions and evaluate passive proxies",
                "probe-directions": "Run paired OpenMM directional micro-probes",
                "oracle-directions": "Independent censored first-hit shooting evaluation",
            }[name],
        )
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--reference", type=Path, required=True)
        if name == "directional":
            command.add_argument("--campaign", type=Path, required=True)
            command.add_argument("--blind", action="store_true")
        else:
            command.add_argument("--directions", type=Path, required=True)
    reanalyze = commands.add_parser(
        "reanalyze-campaign",
        help="Rebuild features in a new directory using existing MD; test data excluded",
    )
    reanalyze.add_argument("--campaign", type=Path, required=True)
    reanalyze.add_argument("--config", type=Path, required=True)
    reanalyze.add_argument("--output", type=Path, required=True)
    configure = commands.add_parser(
        "configure", help="Interactively choose alignment and clustering settings"
    )
    configure.add_argument("--config", type=Path, required=True)
    configure.add_argument("--output", type=Path, required=True)
    equilibrate = commands.add_parser(
        "equilibrate", help="Pressure-equilibrate solvent and export a common starting PDB"
    )
    equilibrate.add_argument("--config", type=Path, required=True)
    equilibrate.add_argument("--prepared-output", type=Path, required=True)
    export_prepared = commands.add_parser(
        "export-prepared",
        help="Export a representative box snapshot from completed NPT preparation",
    )
    export_prepared.add_argument("--run", type=Path, required=True)
    export_prepared.add_argument("--prepared-output", type=Path, required=True)
    export_prepared.add_argument(
        "--snapshot", choices=["mean_volume", "last"], default="mean_volume"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.command == "doctor":
            from openmm import Platform

            for i in range(Platform.getNumPlatforms()):
                platform = Platform.getPlatform(i)
                logger.info(
                    "OpenMM platform: %s (%s)", platform.getName(), platform.getPropertyNames()
                )
            logger.info("openmmplumed: %s", bool(importlib.util.find_spec("openmmplumed")))
            logger.info("torch: %s", bool(importlib.util.find_spec("torch")))
            return
        if args.command == "directional":
            from frustration_es.analysis.directional_validation import run_directional

            run_directional(
                args.campaign,
                args.reference,
                load_config(args.config),
                args.output,
                blind=args.blind,
            )
            return
        if args.command == "probe-directions":
            from frustration_es.directional.probes import run_probe_campaign

            run_probe_campaign(
                args.directions, args.reference, load_config(args.config), args.output
            )
            return
        if args.command == "oracle-directions":
            from frustration_es.directional.oracle import run_oracle_campaign

            run_oracle_campaign(
                args.directions, args.reference, load_config(args.config), args.output
            )
            return
        if args.command == "configure":
            from frustration_es.interactive import configure_analysis

            configure_analysis(args.config, args.output)
            return
        if args.command == "reanalyze-campaign":
            from frustration_es.analysis.reanalyze import reanalyze_campaign

            reanalyze_campaign(args.campaign, args.output, load_config(args.config))
            return
        if args.command == "benchmark":
            from frustration_es.analysis.benchmark import summarize_runs

            summarize_runs(args.runs, args.output)
            return
        if args.command == "physical":
            from frustration_es.analysis.physical import physical_diagnostics
            from frustration_es.plotting.physical import plot_physical

            physical_diagnostics(args.run.resolve())
            plot_physical(args.run.resolve())
            return
        if args.command == "assess":
            from frustration_es.analysis.screening import assess_reference_campaign

            assess_reference_campaign(args.campaign, args.output)
            return
        if args.command == "validate-kinetics":
            from frustration_es.analysis.kinetic_validation import validate_kinetics
            from frustration_es.plotting.kinetic_validation import plot_null_validation

            validate_kinetics(args.campaign, args.output)
            plot_null_validation(args.output)
            return
        if args.command == "augment-reference":
            from frustration_es.simulation.reference_campaign import augment_reference_campaign

            augment_reference_campaign(args.campaign, args.discovery_seeds, args.validation_seeds)
            return
        if args.command == "export-prepared":
            from frustration_es.simulation.equilibrate import export_equilibrated_system

            export_equilibrated_system(
                args.run.resolve(), args.prepared_output.resolve(), args.snapshot
            )
            return
        config = load_config(args.config, require_inputs=args.command != "prepare")
        if getattr(args, "seed", None) is not None:
            config.simulation.seed = args.seed
        if getattr(args, "output", None) is not None:
            config.output.directory = args.output.resolve()
        # Revalidate CLI overrides before any file writes or simulation launch.
        config = type(config).model_validate(config.model_dump())
        run = config.output.directory
        if args.command == "equilibrate":
            from frustration_es.simulation.equilibrate import equilibrate_system

            equilibrate_system(config, args.prepared_output.resolve())
        if args.command == "prepare":
            from frustration_es.simulation.prepare import prepare_alanine

            if args.padding_nm <= config.system.cutoff_nm:
                raise ValueError("padding must exceed the nonbonded cutoff")
            prepare_alanine(config, args.solute, args.padding_nm)
        if args.command in {"simulate", "experiment"}:
            from frustration_es.simulation.runner import run_simulation

            run_simulation(config, checkpoint=getattr(args, "checkpoint", None))
        if args.command in {"analyze", "experiment"}:
            from frustration_es.analysis.pipeline import compute_labels

            compute_labels(run, config)
        if args.command in {"reference", "experiment"}:
            from frustration_es.kinetics.reference import build_reference

            build_reference(run, config)
        if args.command in {"plot", "experiment"}:
            from frustration_es.plotting.diagnostics import plot_diagnostics

            plot_diagnostics(run)
        if args.command == "campaign":
            from frustration_es.enhanced_sampling.controller import run_campaign

            run_campaign(config, args.initial_runs)
        if args.command == "compare":
            from frustration_es.enhanced_sampling.benchmark import compare_strategies

            if any(seed <= 0 or seed >= 2**31 for seed in args.seeds):
                raise ValueError("seeds must be positive integers below 2**31")
            compare_strategies(config, args.initial_runs, args.seeds)
        if args.command == "reference-campaign":
            from frustration_es.simulation.reference_campaign import run_reference_campaign

            run_reference_campaign(
                config, args.discovery_seeds, args.validation_seeds, args.test_seeds
            )
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
