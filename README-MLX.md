# Qwen3-TTS on Mac GPU with MLX

This directory now contains a separate MLX setup for Apple Silicon:

- Environment: `/Users/surfing/tools/qwen3-tts/.venv-mlx`
- MLX model target: `/Users/surfing/tools/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base-8bit-MLX`
- Python wrapper: `/Users/surfing/tools/qwen3-tts/generate_qwen3_tts_mlx.py`
- Shell wrapper: `/Users/surfing/tools/qwen3-tts/run_qwen3_tts_mlx.sh`
- Resume downloader: `/Users/surfing/tools/qwen3-tts/resume_qwen3_tts_mlx_download.sh`

## Why this path

The earlier PyTorch install in this folder works, but in the Codex sandbox it only exposed CPU execution. On Apple Silicon, `mlx-audio` plus an MLX-converted Qwen3-TTS model is the clean way to run on the Mac GPU through Metal.

## Run

From a normal macOS terminal:

```bash
cd /Users/surfing/tools/qwen3-tts
./resume_qwen3_tts_mlx_download.sh
./run_qwen3_tts_mlx.sh \
  --text "你好，欢迎来到 MLX 版本的 Qwen3-TTS。" \
  --ref-audio /absolute/path/to/reference.wav \
  --ref-text "你好，欢迎来到 MLX 版本的 Qwen3-TTS。" \
  --output /Users/surfing/tools/qwen3-tts/outputs/hello.wav \
  --verbose
```

## Notes

- This wrapper is tuned for the `Base` model, so it expects a reference audio plus transcript for voice cloning.
- Supplying `--ref-text` avoids pulling an extra Whisper STT model just to transcribe the reference audio.
- Run this from your normal Terminal.app or iTerm session for real Metal access. The Codex sandbox can block GPU initialization even when MLX is installed correctly.
- If you want a lighter/faster variant later, a 4-bit MLX conversion also exists, but this setup uses the 8-bit model as a better quality/speed balance.
- The `speech_tokenizer` weights are already complete in the main MLX directory. The resume script now focuses on finishing the missing top-level `model.safetensors`.
