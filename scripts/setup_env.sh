#!/usr/bin/env bash
# Reproducible uv-managed .venv; invoking directory does not matter.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
backend=cpu
learning=0
verify=0
while (($#)); do
    case "$1" in
        --backend) backend="${2:?Missing backend}"; shift 2 ;;
        --learning) learning=1; shift ;;
        --verify) verify=1; shift ;;
        -h|--help)
            printf '%s\n' 'Usage: scripts/setup_env.sh [--backend cpu|cuda12|cuda13] [--learning] [--verify]' \
                'Creates .venv using uv.lock. CUDA requires a compatible NVIDIA driver.' \
                'Optional --learning installs PyTorch for later model development.'
            exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' 'uv is required: https://docs.astral.sh/uv/getting-started/installation/' >&2
    exit 1
fi
args=(sync --locked)
case "$backend" in
    cpu) ;;
    cuda12|cuda13) args+=(--extra "$backend") ;;
    *) printf 'Unsupported backend: %s\n' "$backend" >&2; exit 2 ;;
esac
if ((learning)); then args+=(--extra learning); fi
uv "${args[@]}"
# Check compiled scientific packages after dependency resolution (NumPy ABI).
"$ROOT/.venv/bin/python" -c 'import numpy, MDAnalysis, dadapy, mdtraj, pyarrow; print("Scientific dependencies imported successfully")'
"$ROOT/.venv/bin/frustration" doctor
if ((verify)); then "$ROOT/.venv/bin/python" -m openmm.testInstallation; fi
printf '\nEnvironment ready. Activate with: source %q/.venv/bin/activate\n' "$ROOT"
