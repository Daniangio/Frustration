#!/usr/bin/env bash
# Run the installed environment directly to preserve selected CUDA/learning extras.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    printf '%s\n' 'Usage: scripts/run_experiments.sh' \
        'Interactive preparation, smoke/reference simulations, analysis and adaptive campaigns.'
    exit 0
fi
CLI="$ROOT/.venv/bin/frustration"
if [[ ! -x "$CLI" ]]; then
    printf '%s\n' 'Run scripts/setup_env.sh first.' >&2
    exit 1
fi
if [[ ! -t 0 ]]; then
    printf '%s\n' 'This menu needs a terminal. For automation use .venv/bin/frustration --help.' >&2
    exit 2
fi
while true; do
    printf '\n%s\n' 'Frustration experiments' \
        '1) Prepare explicit-water Ala2' '2) Run smoke experiment (2 ps)' \
        '3) Run independent reference seeds' '4) Analyze an existing run' \
        '5) Run adaptive campaign' '6) Check platforms' \
        '7) Run discovery/validation/held-out reference campaign' \
        '8) Assess an independent reference campaign' \
        '9) Pressure-equilibrate solvent and export an NVT starting box' \
        '10) Validate core kinetics and local null controls' \
        '11) Add independent discovery/validation replicas' \
        '12) Configure alignment, clustering space and ADP Z' \
        '13) Reanalyze a campaign with new settings (reuse saved MD)' \
        '14) Analyze passive escape directions (CPU, existing trajectories)' \
        '15) Run paired directional micro-probes (MD)' \
        '16) Run independent directional oracle shooting (MD)' '0) Exit'
    read -r -p 'Choice: ' choice || exit 0
    case "$choice" in
        1) "$CLI" prepare --config configs/ala2_reference.yaml ;;
        2) stamp=$(date +%Y%m%d_%H%M%S_%N)
           "$CLI" experiment --config configs/ala2_smoke.yaml --output "runs/smoke_$stamp" ;;
        3) read -r -p 'Config [configs/ala2_reference.yaml; CUDA: configs/ala2_cuda.yaml]: ' config
           config=${config:-configs/ala2_reference.yaml}
           read -r -p 'Independent positive seeds [12345 23456 34567]: ' seed_text
           read -r -a seeds <<< "${seed_text:-12345 23456 34567}"
           stamp=$(date +%Y%m%d_%H%M%S_%N)
           for seed in "${seeds[@]}"; do
               [[ "$seed" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' 'Invalid seed' >&2; exit 2; }
               "$CLI" experiment --config "$config" --seed "$seed" --output "runs/reference_${stamp}_seed_$seed"
           done ;;
        4) read -r -p 'Config pointing to the existing run: ' config
           "$CLI" analyze --config "$config"
           "$CLI" reference --config "$config"
           "$CLI" plot --config "$config" ;;
        5) read -r -p 'Campaign config [configs/ala2_adaptive.yaml]: ' config
           read -r -p 'Completed initial run directories (space-separated): ' initial_text
           read -r -a initial <<< "$initial_text"
           "$CLI" campaign --config "${config:-configs/ala2_adaptive.yaml}" --initial-runs "${initial[@]}" ;;
        6) "$CLI" doctor ;;
        7) read -r -p 'Config [configs/ala2_equilibrated_reference.yaml; check GPU index and output path]: ' config
           read -r -p 'Discovery seeds [1101 2202 3303]: ' seed_text
           read -r -a discovery <<< "${seed_text:-1101 2202 3303}"
           read -r -p 'Validation seeds [4404 5505]: ' seed_text
           read -r -a validation <<< "${seed_text:-4404 5505}"
           read -r -p 'Held-out test seeds [6606]: ' seed_text
           read -r -a test <<< "${seed_text:-6606}"
           "$CLI" reference-campaign --config "${config:-configs/ala2_equilibrated_reference.yaml}" \
               --discovery-seeds "${discovery[@]}" --validation-seeds "${validation[@]}" \
               --test-seeds "${test[@]}" ;;
        8) read -r -p 'Reference campaign directory: ' campaign
           read -r -p 'New assessment output directory: ' output
           "$CLI" assess --campaign "$campaign" --output "$output" ;;
        9) read -r -p 'NPT config [configs/ala2_density_equilibration.yaml; choose a new run path]: ' config
           read -r -p 'New prepared PDB output path: ' prepared_output
           "$CLI" equilibrate --config "${config:-configs/ala2_density_equilibration.yaml}" \
               --prepared-output "$prepared_output" ;;
        10) read -r -p 'Reference campaign directory: ' campaign
            read -r -p 'New kinetic validation output directory: ' output
            "$CLI" validate-kinetics --campaign "$campaign" --output "$output" ;;
        11) read -r -p 'Completed reference campaign directory: ' campaign
            read -r -p 'New discovery seeds (optional): ' seed_text
            read -r -a discovery <<< "$seed_text"
            read -r -p 'New validation seeds (optional): ' seed_text
            read -r -a validation <<< "$seed_text"
            "$CLI" augment-reference --campaign "$campaign" --discovery-seeds "${discovery[@]}" \
                --validation-seeds "${validation[@]}" ;;
        12) printf '%s\n' 'MDAnalysis examples: all; not element H; protein and backbone;' \
                'resname ACE ALA NME and not element H; resid 1:10 and name N CA C O' \
                'All/heavy include solvent. Invariants are pairwise distances on your selection.'
            read -r -p 'Base config [configs/ala2_equilibrated_reference.yaml]: ' config
            read -r -p 'New config output [configs/custom_analysis.yaml]: ' configured
            "$CLI" configure --config "${config:-configs/ala2_equilibrated_reference.yaml}" \
                --output "${configured:-configs/custom_analysis.yaml}" ;;
        13) read -r -p 'Existing campaign directory: ' campaign
            read -r -p 'Analysis config (use option 12 to create one): ' config
            read -r -p 'New reanalysis campaign directory: ' output
            "$CLI" reanalyze-campaign --campaign "$campaign" --config "$config" --output "$output" ;;
        14) read -r -p 'Campaign [runs/ala2_density_peaks]: ' campaign
            read -r -p 'Frozen reference [reports/ala2_density_peaks_kinetics]: ' reference
            read -r -p 'Directional config [configs/ala2_directional.yaml]: ' config
            read -r -p 'New directional report directory: ' output
            read -r -p 'Strict pre-transition blind split? [y/N]: ' blind
            extra=()
            if [[ "$blind" == y || "$blind" == Y ]]; then extra+=(--blind); fi
            "$CLI" directional --campaign "${campaign:-runs/ala2_density_peaks}" \
                --reference "${reference:-reports/ala2_density_peaks_kinetics}" \
                --config "${config:-configs/ala2_directional.yaml}" --output "$output" "${extra[@]}" ;;
        15|16) read -r -p 'Frozen directions [reports/directional_passive]: ' directions
            read -r -p 'Frozen reference [reports/ala2_density_peaks_kinetics]: ' reference
            read -r -p 'Config with probes/oracle explicitly enabled [configs/ala2_directional_pilot.yaml]: ' config
            read -r -p 'New MD output directory: ' output
            command=probe-directions
            if [[ "$choice" == 16 ]]; then command=oracle-directions; fi
            "$CLI" "$command" --directions "${directions:-reports/directional_passive}" \
                --reference "${reference:-reports/ala2_density_peaks_kinetics}" \
                --config "${config:-configs/ala2_directional_pilot.yaml}" --output "$output" ;;
        0) exit 0 ;;
        *) printf '%s\n' 'Choose a listed number.' ;;
    esac
done
