#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from qwen3_tts_mlx_lib import DEFAULT_MODEL_DIR, validate_model_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate speech with the MLX Qwen3-TTS Base model on Apple Silicon."
    )
    parser.add_argument("--text", required=True, help="Text to synthesize.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_DIR),
        help="Local path to the MLX model directory.",
    )
    parser.add_argument(
        "--ref-audio",
        help="Reference audio path for voice cloning. Recommended for the Base model.",
    )
    parser.add_argument(
        "--ref-text",
        help="Transcript of the reference audio. Provide this to avoid downloading an STT model.",
    )
    parser.add_argument(
        "--voice",
        default="speaker0",
        help="Speaker label used by the model.",
    )
    parser.add_argument(
        "--output",
        default="outputs/qwen3_tts_mlx.wav",
        help="Output wav path.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1200,
        help="Maximum generated audio token count.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--lang-code",
        default="zh",
        help="Language code passed to mlx-audio.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print generation stats from mlx-audio.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import mlx.core as mx
    from mlx_audio.tts.generate import generate_audio
    from mlx_audio.tts.utils import load_model

    model_path = Path(args.model).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise SystemExit(f"Model path does not exist: {model_path}")
    validate_model_dir(model_path)

    if args.ref_audio and not args.ref_text:
        raise SystemExit(
            "--ref-text is required with --ref-audio in this wrapper so we stay fast and avoid pulling an STT model."
        )
    if args.seed is not None and args.seed < 0:
        raise SystemExit("--seed must be >= 0")

    if args.seed is not None:
        mx.random.seed(args.seed)
    model = load_model(str(model_path))

    generate_audio(
        model=model,
        text=args.text,
        voice=args.voice,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        lang_code=args.lang_code,
        file_prefix=output_path.with_suffix("").as_posix(),
        audio_format=output_path.suffix.lstrip(".") or "wav",
        join_audio=True,
        verbose=args.verbose,
    )

    print(f"Saved audio to: {output_path}")


if __name__ == "__main__":
    main()
