"""Strict seven-attribute interface; do not silently guess unsupported requests."""

from dataclasses import dataclass
import math

from coco.music.theory import parse_chord, parse_key, parse_program
from coco.rules.templates import resolve_labels

ATTRIBUTES = ("key", "tempo", "chord_progression", "rhythmic_intensity", "instrumentation", "mood", "genre")


@dataclass
class Targets:
    key: tuple[int, str]
    tempo: float
    chord_progression: list
    chord_beats: list[float]
    rhythmic_intensity: float
    instrumentation: list[int]
    mood: list[str]
    genre: list[str]
    rhythm_pattern: str | None = None
    rhythm_scope: str = "all"
    active_attributes: tuple[str, ...] | None = None

    @property
    def active(self):
        return set(ATTRIBUTES if self.active_attributes is None else self.active_attributes)

    @classmethod
    def from_partial(cls, data, initial):
        """Section requests may omit attributes; omitted fields never become targets."""
        from coco.music.midi import programs, tempo, rhythm_slots, bar_ticks
        from coco.music.theory import Chord, QUALITIES, NAMES, chord_at, estimate_key
        key = estimate_key(initial) or (0, "major")
        bar = bar_ticks(initial)
        vocabulary = [Chord(r, q) for r in range(12) for q in QUALITIES]
        chords = [chord_at(initial, start, min(initial.end, start + bar), vocabulary)
                  for start in range(0, initial.end, bar)]
        total, occupied = rhythm_slots(initial)
        defaults = {
            "key": NAMES[key[0]] + " " + key[1], "tempo": tempo(initial),
            "chord_progression": [c.name if c else NAMES[key[0]] for c in chords],
            "chord_beats": bar / initial.ppq,
            "rhythmic_intensity": len(occupied) / total,
            "instrumentation": sorted(programs(initial)) or [0],
            "mood": "background", "genre": "classical",
        }
        result = cls.from_dict({**defaults, **data})
        result.active_attributes = tuple(a for a in ATTRIBUTES if a in data)
        return result

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("targets must be a JSON object")
        data = dict(data)
        for alias, name in (("instrument", "instrumentation"), ("instruments", "instrumentation"),
                            ("chord", "chord_progression")):
            if alias in data:
                if name in data:
                    raise ValueError(f"Specify only one of {alias} and {name}")
                data[name] = data.pop(alias)
        unknown = set(data) - set(ATTRIBUTES) - {"chord_beats"}
        missing = set(ATTRIBUTES) - set(data)
        if unknown or missing:
            raise ValueError(f"Target fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
        key = parse_key(data["key"])
        tempo = numeric(data["tempo"], "tempo", 4, 1000)
        rhythm_value = data["rhythmic_intensity"]
        pattern, scope = None, "all"
        if isinstance(rhythm_value, dict):
            from coco.rules.rhythm import resolve_pattern, default_density
            if set(rhythm_value) - {"density", "pattern", "scope"}:
                raise ValueError("Unknown rhythmic_intensity fields; use density, pattern, scope")
            pattern = resolve_pattern(rhythm_value["pattern"]) if "pattern" in rhythm_value else None
            scope = rhythm_value.get("scope", "drums" if pattern else "all")
            if scope not in {"all", "drums", "pitched"} or (pattern and scope != "drums"):
                raise ValueError("Named patterns require drums scope; density-only supports all/drums/pitched")
            rhythm_value = rhythm_value.get("density", default_density(pattern) if pattern else None)
        rhythm = numeric(rhythm_value, "rhythmic_intensity density", 0, 1)
        chords = data["chord_progression"]
        if isinstance(chords, str):
            chords = [v.strip() for v in chords.split(",")]
        if not isinstance(chords, list) or not chords:
            raise ValueError("chord_progression must be a nonempty array of chord symbols")
        chords = [parse_chord(v, key) for v in chords]
        beats = data.get("chord_beats", [4.] * len(chords))
        if isinstance(beats, (int, float)):
            beats = [beats] * len(chords)
        if not isinstance(beats, list) or len(beats) != len(chords):
            raise ValueError("chord_beats must be a number or one duration per chord")
        beats = [numeric(v, "chord_beats", .0625, 128) for v in beats]
        instruments = data["instrumentation"]
        if not isinstance(instruments, list):
            instruments = [instruments]
        if not instruments:
            raise ValueError("instrumentation must contain at least one pitched GM instrument")
        instruments = sorted(set(parse_program(v) for v in instruments))
        if len(instruments) > 15:
            raise ValueError("At most 15 pitched GM instruments (percussion channel is reserved)")
        return cls(key, tempo, chords, beats, rhythm, instruments,
                   resolve_labels(data["mood"], "mood"), resolve_labels(data["genre"], "genre"),
                   pattern, scope)

    def windows(self, state):
        tick, i = 0, 0
        result = []
        while tick < state.end:
            j = i % len(self.chord_progression)
            end = min(state.end, tick + max(1, round(self.chord_beats[j] * state.ppq)))
            result.append((tick, end, self.chord_progression[j]))
            tick, i = end, i + 1
        return result


def numeric(v, name, low, high):
    if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or not low <= v <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return float(v)
