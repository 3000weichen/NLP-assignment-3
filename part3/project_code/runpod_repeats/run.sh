#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_XET=1
export USE_HUB_KERNELS=NO
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
command -v uv >/dev/null || python3 -m pip install uv
if [[ -x ../runpod_scale/.venv-runpod/bin/python ]]; then
    PYTHON="$(cd ../runpod_scale && pwd)/.venv-runpod/bin/python"
elif [[ -x ../runpod_adaptation/.venv-runpod/bin/python ]]; then
    PYTHON="$(cd ../runpod_adaptation && pwd)/.venv-runpod/bin/python"
else
    if [[ ! -x .venv-runpod/bin/python ]]; then
        uv venv --python 3.12 .venv-runpod
    fi
    PYTHON="$(pwd)/.venv-runpod/bin/python"
    uv pip install --python "$PYTHON" --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
fi
uv pip install --python "$PYTHON" -r requirements-runtime.txt
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); assert torch.__version__.startswith("2.9.0"); print(torch.cuda.get_device_name(0))'
"$PYTHON" run_repeats.py --validate-only
"$PYTHON" run_repeats.py --self-test
RUN_ID="$(date -u +%Y%m%d_%H%M%S)"
mkdir -p logs
OUTPUT="results/$RUN_ID"
STATUS=0
"$PYTHON" -u run_repeats.py --output "$OUTPUT" 2>&1 | tee "logs/$RUN_ID.log" || STATUS=$?
"$PYTHON" - "$OUTPUT" "$RUN_ID" "$STATUS" <<'PY'
import json
import sys
import zipfile
from pathlib import Path
output = Path(sys.argv[1])
run_id = sys.argv[2]
status = int(sys.argv[3])
state = Path('logs') / f'{run_id}_status.json'
state.write_text(json.dumps({'exit_code':status,'completed':status==0},indent=2))
suffix = '' if status==0 else '_failed'
archive = Path(f'runpod_repeats_results_{run_id}{suffix}.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for file in output.rglob('*'):
        if file.is_file(): z.write(file,file.as_posix())
    for file in [Path('logs')/f'{run_id}.log',state,Path('run_repeats.py'),Path('training_core.py'),
                 Path('protocol.json'),Path('reference_seed42.json'),Path('requirements-runtime.txt'),Path('run.sh')]:
        z.write(file,file.as_posix())
print('Download this archive (check status before treating as complete):',archive)
PY
exit "$STATUS"
