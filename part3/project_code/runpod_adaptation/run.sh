#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PHASE="${1:-all}"
case "$PHASE" in all|prompting|lora) ;; *) echo 'Use: bash run.sh [all|prompting|lora]'; exit 1 ;; esac
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_XET=1
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
command -v uv >/dev/null || python3 -m pip install uv
if [[ -x ../runpod_scale/.venv-runpod/bin/python ]]; then
    PYTHON="$(cd ../runpod_scale && pwd)/.venv-runpod/bin/python"
else
    if [[ ! -x .venv-runpod/bin/python ]]; then
        uv venv --python 3.12 .venv-runpod
    fi
    PYTHON="$(pwd)/.venv-runpod/bin/python"
    uv pip install --python "$PYTHON" --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
fi
uv pip install --python "$PYTHON" -r requirements-runtime.txt
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); assert torch.__version__.startswith("2.9.0"); print(torch.cuda.get_device_name(0))'
"$PYTHON" run_experiments.py --validate-only
"$PYTHON" run_experiments.py --self-test
RUN_ID="$(date -u +%Y%m%d_%H%M%S)_$PHASE"
mkdir -p logs
OUTPUT="results/$RUN_ID"
"$PYTHON" -u run_experiments.py --phase "$PHASE" --output "$OUTPUT" 2>&1 | tee "logs/$RUN_ID.log"
"$PYTHON" - "$OUTPUT" "$RUN_ID" <<'PY'
import sys
import zipfile
from pathlib import Path
output = Path(sys.argv[1])
run_id = sys.argv[2]
archive = Path(f'runpod_adaptation_results_{run_id}.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for file in output.rglob('*'):
        if file.is_file():
            z.write(file, file.as_posix())
    for file in [Path('logs') / f'{run_id}.log', Path('run_experiments.py'),
                 Path('protocol.json'), Path('requirements-runtime.txt'), Path('run.sh')]:
        z.write(file, file.as_posix())
print('Download this results archive:', archive)
PY
