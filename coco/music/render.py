"""Audible PCM rendering with no extra dependency, or real GM SoundFont rendering."""

from array import array
from contextlib import contextmanager
from bisect import bisect_right
from functools import lru_cache
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import wave
import tempfile
import uuid

from coco.music.midi import load, tempo_events, to_midi


def resolve_audio_runtime(root, soundfont=None, fluidsynth="fluidsynth"):
    """Resolve explicit settings, local portable assets, or system installations."""
    root = Path(root)
    executable = (os.environ.get("COCO_FLUIDSYNTH") or fluidsynth) if fluidsynth == "fluidsynth" else fluidsynth
    executable = shutil.which(str(executable))
    if not executable and fluidsynth == "fluidsynth" and not os.environ.get("COCO_FLUIDSYNTH"):
        executable = next((str(p.resolve()) for p in sorted((root / "data/audio/fluidsynth").rglob("fluidsynth.exe"))), None)
    if not executable:
        raise ValueError("FluidSynth is unavailable; install it or set --fluidsynth /path/to/executable")
    explicit_font = soundfont or os.environ.get("COCO_SOUNDFONT")
    fonts = [Path(explicit_font)] if explicit_font else [root / "data/audio/default.sf2",
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"), Path("/usr/share/sounds/sf2/TimGM6mb.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2")]
    font = next((p.resolve() for p in fonts if p.is_file()), None)
    if font is None:
        raise ValueError("GM SoundFont is unavailable; provide --soundfont /path/to/GM.sf2 or data/audio/default.sf2")
    return font, executable


@contextmanager
def temporary_workspace():
    # Ordinary inherited ACLs also work under Windows sandbox tokens.
    base = Path(tempfile.gettempdir()).resolve()
    directory = base / ("coco_audio_" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        assert directory.resolve().is_relative_to(base)
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()


def timing(state):
    changes = tempo_events(state)
    ticks, seconds = [changes[0][0]], [0.]
    for (previous, bpm), (tick, _) in zip(changes, changes[1:]):
        ticks.append(tick)
        seconds.append(seconds[-1] + (tick - previous) * bpm / 1e6 / state.ppq)
    def at(tick):
        i = bisect_right(ticks, tick) - 1
        return seconds[i] + (tick - ticks[i]) * changes[i][1] / 1e6 / state.ppq
    return at


@lru_cache(maxsize=16)
def wavetable(family):
    # Audible GM-family approximations, not authentic sampled instruments.
    harmonics = ((1, .35, .12), (1, .1, .35), (1, .5, .2), (1, .6, .25),
                 (1, .12, .08), (1, .5, .3), (1, .4, .16), (1, .2, .05),
                 (1, .15, .08), (1, .5, .4), (1, .3, .2), (1, .2, .1),
                 (1, .05, .4), (1, .5, .1), (1, .25, .05), (1, .1, .1))[family]
    norm = sum(harmonics)
    return [sum(a * math.sin(2 * math.pi * (h + 1) * i / 2048)
                for h, a in enumerate(harmonics)) / norm for i in range(2048)]


def render_builtin(state, output, sample_rate=24000):
    at = timing(state)
    duration = at(state.end)
    if not .01 <= duration <= 240 or not state.notes:
        raise ValueError("Built-in rendering supports nonempty music up to 240 seconds")
    if len(state.notes) > 20000:
        raise ValueError("Built-in renderer note budget exceeded; use FluidSynth")
    audio = array("f", [0.]) * math.ceil((duration + .3) * sample_rate)
    program_events = {}
    for track in state.events:
        for tick, event in track:
            if event.type == "program_change":
                program_events.setdefault(event.channel, []).append((tick, event.program))
    for events in program_events.values():
        events.sort(key=lambda item: item[0])
    for index, note in enumerate(state.notes):
        start, end = round(at(note.start) * sample_rate), round(at(note.end) * sample_rate)
        length = max(1, end - start)
        programs = [program for tick, program in program_events.get(note.channel, []) if tick <= note.start]
        family = (programs[-1] if programs else 0) // 8
        table = wavetable(family)
        step = 440 * 2 ** ((note.pitch - 69) / 12) * 2048 / sample_rate
        rng = random.Random(index + note.pitch * 1009)
        release = round(.06 * sample_rate)
        for offset in range(min(length + release, len(audio) - start)):
            t = offset / sample_rate
            attack = min(1., offset / max(1, .008 * sample_rate))
            ending = min(1., max(0., (length + release - offset) / max(1, release)))
            decay = math.exp(-t * (2.2 if family in {0, 1, 3, 4, 12, 13} else .35))
            if note.channel == 9:
                value = (rng.random() * 2 - 1) * math.exp(-t * 25)
                if note.pitch in {35, 36}:
                    value = math.sin(2 * math.pi * (55 * t + 12 * (1 - math.exp(-t * 25)))) * math.exp(-t * 18)
            else:
                value = table[int(offset * step) % 2048] * decay
            audio[start + offset] += value * attack * ending * note.velocity / 127
    peak = max(abs(v) for v in audio)
    if peak < 1e-8:
        raise RuntimeError("Rendered audio is silent")
    pcm = array("h", (round(v / peak * 28000) for v in audio))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(output), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())
    return {"renderer": "builtin_additive_gm_family_approximation", "soundfont_used": False,
            "duration_seconds": len(audio) / sample_rate, "sample_rate": sample_rate,
            "channels": 1, "rms": math.sqrt(sum(v*v for v in audio) / len(audio)) / peak,
            "limitation": "GM programs affect approximate timbre, not authentic instrument samples; no pedal/pitch-bend synthesis"}


def render(state, output, backend="fluidsynth", soundfont=None, fluidsynth="fluidsynth"):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if backend == "builtin":
        return render_builtin(state, output)
    if backend != "fluidsynth" or not soundfont:
        raise ValueError("FluidSynth rendering requires --soundfont path/to/file.sf2")
    font = Path(soundfont).resolve(strict=True)
    with temporary_workspace() as temporary:
        midi = Path(temporary) / "condition.mid"
        to_midi(state).save(midi)
        result = subprocess.run([fluidsynth, "-ni", "-r", "24000", "-T", "wav", "-O", "s16",
                                 "-o", "synth.reverb.active=0", "-o", "synth.chorus.active=0", "-F",
                                 str(output), str(font), str(midi)], capture_output=True, timeout=180)
        if result.returncode or not output.is_file():
            raise RuntimeError("FluidSynth rendering failed: " + result.stderr.decode("utf-8", errors="replace")[-1200:])
    with wave.open(str(output), "rb") as stream:
        count, rate = stream.getnframes(), stream.getframerate()
        samples = array("h", stream.readframes(count))
        if not samples or not any(samples):
            raise RuntimeError("FluidSynth returned empty/silent audio")
        return {"renderer": "fluidsynth", "soundfont_used": True, "sample_rate": rate,
                "channels": stream.getnchannels(), "duration_seconds": count / rate,
                "soundfont": str(font), "fluidsynth": str(fluidsynth),
                "reverb": False, "chorus": False}
