#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT_DIR/.venv-mlx/bin/activate"

if [[ ! -f "$ROOT_DIR/Qwen3-TTS-12Hz-1.7B-Base-8bit-MLX/model.safetensors" ]]; then
  echo "MLX main weight file is missing."
  echo "Run: $ROOT_DIR/resume_qwen3_tts_mlx_download.sh"
  echo
fi

python "$ROOT_DIR/generate_qwen3_tts_mlx.py" "$@"
