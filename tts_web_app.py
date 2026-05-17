from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from qwen3_tts_mlx_lib import DEFAULT_MODEL_DIR, ROOT_DIR, validate_model_dir


WEB_DIR = ROOT_DIR / "web"
OUTPUT_DIR = ROOT_DIR / "outputs"
VOICE_DIR = ROOT_DIR / "voice_profiles"
UPLOAD_DIR = ROOT_DIR / "uploads"
MODEL_DIR = DEFAULT_MODEL_DIR
BUILTIN_VOICES = [
    {"id": "Vivian", "name": "Vivian", "language": "Chinese"},
    {"id": "Serena", "name": "Serena", "language": "Chinese"},
    {"id": "Uncle_Fu", "name": "Uncle_Fu", "language": "Chinese"},
    {"id": "Dylan", "name": "Dylan", "language": "Chinese (Beijing Dialect)"},
    {"id": "Eric", "name": "Eric", "language": "Chinese (Sichuan Dialect)"},
    {"id": "Ryan", "name": "Ryan", "language": "English"},
    {"id": "Aiden", "name": "Aiden", "language": "English"},
]

OUTPUT_DIR.mkdir(exist_ok=True)
VOICE_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Qwen3-TTS MLX Web")
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")
app.mount("/voice_profiles", StaticFiles(directory=VOICE_DIR), name="voice_profiles")

_model = None
_model_lock = threading.Lock()
_generate_lock = threading.Lock()


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", value)
    value = value.strip("-")
    return value or f"voice-{uuid.uuid4().hex[:8]}"


def get_model():
    global _model
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model
        validate_model_dir(MODEL_DIR)
        from mlx_audio.tts.utils import load_model

        _model = load_model(str(MODEL_DIR))
        return _model


def save_upload(upload: UploadFile, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as file_obj:
        shutil.copyfileobj(upload.file, file_obj)


def profile_manifest_path(profile_dir: Path) -> Path:
    return profile_dir / "profile.json"


def load_profiles() -> list[dict]:
    profiles: list[dict] = []
    for profile_dir in sorted(VOICE_DIR.iterdir()):
        manifest = profile_manifest_path(profile_dir)
        if not manifest.exists():
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["audio_url"] = f"/voice_profiles/{profile_dir.name}/{data['audio_file']}"
        profiles.append(data)
    return profiles


def resolve_profile(profile_id: str) -> dict:
    for profile in load_profiles():
        if profile["id"] == profile_id:
            return profile
    raise HTTPException(status_code=404, detail="Voice profile not found.")


def split_sentences(text: str) -> str:
    sentences = re.split(r"(?<=[。！？!?；;])\s*", text)
    return "\n".join(sentence.strip() for sentence in sentences if sentence.strip())


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


STYLE_PRESETS = [
    {"id": "neutral", "label": "自然", "instruct": ""},
    {"id": "warm", "label": "温柔", "instruct": "用温柔、自然、放松的语气说。"},
    {"id": "happy", "label": "开心", "instruct": "用开心、轻快、明亮的语气说。"},
    {"id": "calm", "label": "平静", "instruct": "用平静、稳定、克制的语气说。"},
    {"id": "serious", "label": "严肃", "instruct": "用严肃、清晰、稳重的语气说。"},
]


@app.get("/api/voices")
def list_voices():
    return {"builtin_voices": BUILTIN_VOICES, "style_presets": STYLE_PRESETS}


@app.post("/api/voices")
def create_voice(
    name: str = Form(...),
    ref_text: str = Form(...),
    ref_audio: UploadFile = File(...),
):
    if not ref_audio.filename:
        raise HTTPException(status_code=400, detail="Reference audio is required.")

    voice_id = slugify(name)
    profile_dir = VOICE_DIR / voice_id
    profile_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(ref_audio.filename).suffix or ".wav"
    audio_name = f"reference{suffix}"
    save_upload(ref_audio, profile_dir / audio_name)

    manifest = {
        "id": voice_id,
        "name": name.strip(),
        "ref_text": ref_text.strip(),
        "audio_file": audio_name,
    }
    profile_manifest_path(profile_dir).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest["audio_url"] = f"/voice_profiles/{voice_id}/{audio_name}"
    return manifest


@app.post("/api/generate")
def generate(
    text: str = Form(...),
    builtin_voice: str = Form(...),
    instruct: str | None = Form(default=None),
    style_preset: str | None = Form(default=None),
    seed: int | None = Form(default=None),
):
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")
    if builtin_voice not in {voice["id"] for voice in BUILTIN_VOICES}:
        raise HTTPException(status_code=400, detail="Unsupported built-in voice.")
    if seed is not None and seed < 0:
        raise HTTPException(status_code=400, detail="Seed must be >= 0.")
    actual_seed = seed if seed is not None else secrets.randbelow(2**31 - 1)

    preset_lookup = {preset["id"]: preset["instruct"] for preset in STYLE_PRESETS}
    final_instruct = (instruct or "").strip()
    if style_preset and style_preset in preset_lookup and not final_instruct:
        final_instruct = preset_lookup[style_preset]

    output_name = f"tts_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
    output_prefix = OUTPUT_DIR / output_name.replace(".wav", "")

    try:
        with _generate_lock:
            model = get_model()
            import mlx.core as mx
            from mlx_audio.tts.generate import generate_audio

            mx.random.seed(actual_seed)

            generate_audio(
                model=model,
                text=split_sentences(text),
                voice=builtin_voice,
                instruct=final_instruct or None,
                max_tokens=4096,
                temperature=0.2,
                top_k=20,
                top_p=0.8,
                lang_code="auto",
                file_prefix=output_prefix.as_posix(),
                audio_format="wav",
                join_audio=True,
                verbose=True,
            )
    except SystemExit as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    output_path = output_prefix.with_suffix(".wav")
    if not output_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Audio generation finished but no output file was created.",
        )

    return JSONResponse(
        {
            "audio_url": f"/outputs/{output_path.name}",
            "filename": output_path.name,
            "seed": actual_seed,
        }
    )
