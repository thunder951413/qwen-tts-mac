from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT_DIR / "Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit-MLX"


def validate_model_dir(model_path: Path) -> None:
    required = [
        model_path / "model.safetensors",
        model_path / "speech_tokenizer" / "model.safetensors",
    ]
    missing = [path for path in required if not path.exists()]
    if not missing:
        return

    partials = [Path(f"{path}.part") for path in missing if Path(f"{path}.part").exists()]
    lines = [
        f"Model weights are incomplete in: {model_path}",
        "Missing files:",
    ]
    lines.extend(f"  - {path}" for path in missing)
    if partials:
        lines.append("Partial downloads found:")
        lines.extend(f"  - {path}" for path in partials)
    lines.append(
        "Resume the model download first with: ./resume_qwen3_tts_mlx_download.sh"
    )
    raise SystemExit("\n".join(lines))
