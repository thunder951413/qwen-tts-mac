#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="$ROOT_DIR/Qwen3-TTS-12Hz-1.7B-Base-8bit-MLX"
TOKENIZER_DIR="$MODEL_DIR/speech_tokenizer"

mkdir -p "$MODEL_DIR" "$TOKENIZER_DIR"

download() {
  local url="$1"
  local target="$2"

  echo "Resuming download: $target"
  curl -L --fail -C - --output "$target.part" "$url"
  mv "$target.part" "$target"
}

download \
  "https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit/resolve/main/model.safetensors" \
  "$MODEL_DIR/model.safetensors"

if [[ ! -f "$TOKENIZER_DIR/model.safetensors" ]]; then
  download \
    "https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit/resolve/main/speech_tokenizer/model.safetensors" \
    "$TOKENIZER_DIR/model.safetensors"
fi

echo
echo "MLX model download complete:"
echo "  $MODEL_DIR"
