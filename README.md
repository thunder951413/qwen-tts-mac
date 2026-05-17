# Qwen3-TTS MLX Web

Local Qwen3-TTS tooling for Apple Silicon using MLX.

## Run the Web UI

```bash
./run_qwen3_tts_web.sh
```

Open http://127.0.0.1:7860.

## Models

Model folders are intentionally ignored by git. Use the download scripts to restore them:

```bash
./resume_qwen3_tts_customvoice_download.sh
./resume_qwen3_tts_mlx_download.sh
```

## Main Files

- `tts_web_app.py`: FastAPI server
- `web/index.html`: local browser UI
- `qwen3_tts_mlx_lib.py`: shared model path and validation helpers
- `generate_qwen3_tts_mlx.py`: CLI wrapper
