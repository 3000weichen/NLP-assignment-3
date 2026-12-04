#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_XET=1
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
command -v nvidia-smi >/dev/null || { echo 'Start a RunPod GPU instance first.'; exit 1; }
nvidia-smi
command -v uv >/dev/null || python3 -m pip install uv
if [[ ! -x .venv-runpod/bin/python ]]; then
    uv venv --python 3.12 .venv-runpod
fi
uv pip install --python .venv-runpod/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
uv pip install --python .venv-runpod/bin/python -r requirements-runtime.txt
.venv-runpod/bin/python run_comparison.py --validate-only
RUN_ID="$(date -u +%Y%m%d_%H%M%S)"
mkdir -p logs
OUTPUT="results/$RUN_ID"
.venv-runpod/bin/python -u run_comparison.py --output "$OUTPUT" 2>&1 | tee "logs/$RUN_ID.log"
.venv-runpod/bin/python - "$OUTPUT" "$RUN_ID" <<'PY'
import sys
import zipfile
from pathlib import Path
output = Path(sys.argv[1])
run_id = sys.argv[2]
archive = Path(f'runpod_results_{run_id}.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for file in output.rglob('*'):
        if file.is_file():
            z.write(file, file.as_posix())
    for file in [Path('logs') / f'{run_id}.log', Path('run_comparison.py'),
                 Path('frozen_inputs.json'), Path('requirements-runtime.txt'), Path('run.sh')]:
        z.write(file, file.as_posix())
print('Download this results archive:', archive)
PY
