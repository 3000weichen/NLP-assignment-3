#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_XET=1
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
if [[ -x ../runpod_scale/.venv-runpod/bin/python ]]; then
    PYTHON="$(cd ../runpod_scale && pwd)/.venv-runpod/bin/python"
else
    command -v uv >/dev/null || python3 -m pip install uv
    if [[ ! -x .venv-runpod/bin/python ]]; then
        uv venv --python 3.12 .venv-runpod
    fi
    uv pip install --python .venv-runpod/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
    uv pip install --python .venv-runpod/bin/python -r requirements-runtime.txt
    PYTHON="$(pwd)/.venv-runpod/bin/python"
fi
"$PYTHON" -c 'import torch,transformers; assert torch.cuda.is_available(); assert torch.__version__.startswith("2.9.0"); assert transformers.__version__=="5.25.1"; print(torch.cuda.get_device_name(0))'
"$PYTHON" run_calibration.py --validate-only
RUN_ID="$(date -u +%Y%m%d_%H%M%S)"
mkdir -p logs
OUTPUT="results/$RUN_ID"
"$PYTHON" -u run_calibration.py --output "$OUTPUT" 2>&1 | tee "logs/$RUN_ID.log"
"$PYTHON" - "$OUTPUT" "$RUN_ID" <<'PY'
import sys
import zipfile
from pathlib import Path
output = Path(sys.argv[1])
run_id = sys.argv[2]
archive = Path(f'runpod_calibration_results_{run_id}.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for file in output.rglob('*'):
        if file.is_file():
            z.write(file, file.as_posix())
    for file in [Path('logs') / f'{run_id}.log', Path('run_calibration.py'),
                 Path('calibration_inputs.json'), Path('requirements-runtime.txt'), Path('run.sh')]:
        z.write(file, file.as_posix())
print('Download this results archive:', archive)
PY
