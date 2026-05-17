#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="$ROOT_DIR/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit-MLX"
TOKENIZER_DIR="$MODEL_DIR/speech_tokenizer"
REPO="mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit"

mkdir -p "$MODEL_DIR" "$TOKENIZER_DIR"

download_meta() {
  local repo_path="$1"
  local local_dir="$2"
  local filename="$3"

  if [[ -f "$local_dir/$filename" ]]; then
    return
  fi

  "$ROOT_DIR/.venv-mlx/bin/hf" download \
    --include "$filename" \
    --local-dir "$local_dir" \
    "$repo_path"
}

download_meta "$REPO" "$MODEL_DIR" ".gitattributes"
download_meta "$REPO" "$MODEL_DIR" "README.md"
download_meta "$REPO" "$MODEL_DIR" "config.json"
download_meta "$REPO" "$MODEL_DIR" "generation_config.json"
download_meta "$REPO" "$MODEL_DIR" "merges.txt"
download_meta "$REPO" "$MODEL_DIR" "model.safetensors.index.json"
download_meta "$REPO" "$MODEL_DIR" "preprocessor_config.json"
download_meta "$REPO" "$MODEL_DIR" "tokenizer_config.json"
download_meta "$REPO" "$MODEL_DIR" "vocab.json"
download_meta "$REPO" "$MODEL_DIR" "speech_tokenizer/config.json"
download_meta "$REPO" "$MODEL_DIR" "speech_tokenizer/configuration.json"
download_meta "$REPO" "$MODEL_DIR" "speech_tokenizer/preprocessor_config.json"

download() {
  local url="$1"
  local target="$2"

  if [[ -f "$target" ]]; then
    echo "Already present: $target"
    return
  fi

  echo "Resuming download: $target"
  curl -L --fail -C - --output "$target.part" "$url"
  mv "$target.part" "$target"
}

download \
  "https://huggingface.co/$REPO/resolve/main/model.safetensors" \
  "$MODEL_DIR/model.safetensors"

download \
  "https://huggingface.co/$REPO/resolve/main/speech_tokenizer/model.safetensors" \
  "$TOKENIZER_DIR/model.safetensors"

echo
echo "CustomVoice MLX model download complete:"
echo "  $MODEL_DIR"
