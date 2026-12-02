"""Real FluidSynth rendering and MidiCaps-compatible Essentia tag inference.

Install the optional runtime on Linux. There is deliberately no fake fallback.
Model weights have their own licenses; inspect metadata before using them.
"""

import json
import importlib
import math
from pathlib import Path
import shutil
import subprocess
import urllib.request

from coco.music.midi import to_midi
from coco.rules.templates import GENRE_LABELS, MOOD_LABELS
from coco.music.render import temporary_workspace

MODELS = {
    "embedding": ("feature-extractors/discogs-effnet", "discogs-effnet-bs64-1"),
    "genre": ("classification-heads/mtg_jamendo_genre", "mtg_jamendo_genre-discogs-effnet-1"),
    "mood": ("classification-heads/mtg_jamendo_moodtheme", "mtg_jamendo_moodtheme-discogs-effnet-1"),
}


def download_models(directory, direct=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if direct else []))
    for folder, name in MODELS.values():
        for extension in ("json", "pb"):
            path = directory / f"{name}.{extension}"
            if path.is_file() and path.stat().st_size > 0:
                continue
            url = f"https://essentia.upf.edu/models/{folder}/{name}.{extension}"
            temporary = path.with_suffix(path.suffix + ".part")
            try:
                with opener.open(url, timeout=180) as response, temporary.open("wb") as stream:
                    if "text/html" in response.headers.get("Content-Type", ""):
                        raise ValueError("Model server returned HTML instead of a model file")
                    while block := response.read(1024 * 1024):
                        stream.write(block)
                if not temporary.stat().st_size:
                    raise ValueError("Downloaded an empty model file")
                if extension == "json":
                    json.loads(temporary.read_text(encoding="utf-8"))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return {"directory": str(directory.resolve()), "files": [p.name for p in model_paths(directory).values()]}


def model_paths(directory):
    return {f"{key}.{extension}": Path(directory) / f"{name}.{extension}"
            for key, (_, name) in MODELS.items() for extension in ("pb", "json")}


def validate_model_files(directory):
    paths = model_paths(directory)
    for path in paths.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing/empty model file: {path}; run python run.py --download-models")
    for key, labels in (("mood", MOOD_LABELS), ("genre", GENRE_LABELS)):
        metadata = json.loads(paths[key + ".json"].read_text(encoding="utf-8"))
        if tuple(metadata.get("classes", [])) != labels:
            raise ValueError(f"{key} model label order differs from the pinned vocabulary")
        names = {v.get("name") for v in metadata.get("schema", {}).get("outputs", [])}
        if "model/Sigmoid" not in names:
            raise ValueError(f"{key} metadata does not declare model/Sigmoid")
    embedding = json.loads(paths["embedding.json"].read_text(encoding="utf-8"))
    if not any(v.get("name") == "PartitionedCall:1" and v.get("shape", [])[-1:] == [1280]
               for v in embedding.get("schema", {}).get("outputs", [])):
        raise ValueError("Embedding metadata does not declare the required 1280-D output")
    return paths


def runtime_status(directory, soundfont=None, fluidsynth="fluidsynth"):
    missing = []
    if not soundfont or not Path(soundfont).is_file():
        missing.append("GM SoundFont: provide --soundfont path/to/file.sf2")
    if shutil.which(fluidsynth) is None:
        missing.append("FluidSynth executable: install it or provide --fluidsynth")
    try:
        validate_model_files(directory)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        missing.append(str(error))
    try:
        importlib.import_module("numpy")
        standard = importlib.import_module("essentia.standard")
        if not all(hasattr(standard, name) for name in ("MonoLoader", "TensorflowPredict2D", "TensorflowPredictEffnetDiscogs")):
            missing.append("Essentia has no TensorFlow algorithms; install essentia-tensorflow, not plain essentia")
    except (ImportError, OSError) as error:
        missing.append("NumPy / essentia-tensorflow unavailable: " + type(error).__name__)
    return {"backend": "mtg_jamendo_discogs_effnet", "ready_for_model_loading": not missing,
            "missing": missing, "mood_labels": len(MOOD_LABELS), "genre_labels": len(GENRE_LABELS),
            "model_directory": str(Path(directory).resolve()),
            "note": "A successful dependency check is not a model-inference accuracy test"}


def probability_table(values, labels):
    if len(values.shape) != 2 or not values.shape[0] or values.shape[1] != len(labels):
        raise ValueError(f"Unexpected classifier output shape {values.shape}; expected patches x {len(labels)}")
    totals = [0.] * len(labels)
    for row in values:
        for i, raw in enumerate(row):
            value = float(raw)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("MTG model returned a non-finite or out-of-range probability")
            totals[i] += value
    return {label: totals[i] / values.shape[0] for i, label in enumerate(labels)}


class EssentiaTagger:
    def __init__(self, model_directory, soundfont, fluidsynth="fluidsynth", timeout=180):
        status = runtime_status(model_directory, soundfont, fluidsynth)
        if status["missing"]:
            raise RuntimeError("MTG backend unavailable; no template fallback: " + "; ".join(status["missing"]))
        self.soundfont = Path(soundfont).resolve(strict=True)
        self.fluidsynth, self.timeout = fluidsynth, timeout
        paths = validate_model_files(model_directory)
        try:
            from essentia.standard import MonoLoader, TensorflowPredict2D, TensorflowPredictEffnetDiscogs
        except ImportError as e:
            raise RuntimeError("Real audio scoring needs Linux essentia-tensorflow; see README") from e
        self.loader = MonoLoader
        self.embedding = TensorflowPredictEffnetDiscogs(
            graphFilename=str(paths["embedding.pb"]), output="PartitionedCall:1")
        self.heads = {key: TensorflowPredict2D(graphFilename=str(paths[key + ".pb"]),
                                            input="model/Placeholder", output="model/Sigmoid")
                      for key in ("mood", "genre")}

    def __call__(self, state):
        with temporary_workspace() as directory:
            midi, audio = Path(directory) / "candidate.mid", Path(directory) / "candidate.wav"
            to_midi(state).save(midi)
            completed = subprocess.run([self.fluidsynth, "-ni", "-r", "16000", "-T", "wav", "-O", "s16",
                "-o", "synth.reverb.active=0", "-o", "synth.chorus.active=0",
                "-F", str(audio), str(self.soundfont), str(midi)],
                capture_output=True, text=True, timeout=self.timeout, check=False)
            if completed.returncode or not audio.is_file():
                raise RuntimeError("FluidSynth failed: " + completed.stderr[-2000:])
            wave = self.loader(filename=str(audio), sampleRate=16000, resampleQuality=1)()
            if not len(wave):
                raise ValueError("Renderer returned empty audio")
            # EffNet uses ~5-second input patches. Pad short MIDI fragments explicitly.
            if len(wave) < 16000 * 6:
                import numpy as np
                wave = np.pad(wave, (0, 16000 * 6 - len(wave)))
            embeddings = self.embedding(wave)
            if len(embeddings.shape) != 2 or not embeddings.shape[0] or embeddings.shape[1] != 1280:
                raise ValueError("Discogs-EffNet did not produce patches x 1280 embeddings")
            result = {}
            for key, labels in (("mood", MOOD_LABELS), ("genre", GENRE_LABELS)):
                values = self.heads[key](embeddings)
                result[key] = probability_table(values, labels)
            return result
