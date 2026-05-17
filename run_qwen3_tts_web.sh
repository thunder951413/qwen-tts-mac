#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT_DIR/.venv-mlx/bin/activate"

APP_PORT="${APP_PORT:-7860}"
APP_HOST="${APP_HOST:-127.0.0.1}"

if [[ ! -f "$ROOT_DIR/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit-MLX/model.safetensors" ]]; then
  echo "MLX main weight file is missing."
  echo "Run: $ROOT_DIR/resume_qwen3_tts_customvoice_download.sh"
  echo
fi

exec python -m uvicorn tts_web_app:app --host "$APP_HOST" --port "$APP_PORT"
