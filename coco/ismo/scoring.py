"""All seven violations, sparse piano-roll distance, and optional audio scores."""

from collections import defaultdict
from dataclasses import dataclass
import math

from coco.music.midi import State, fingerprint, programs, rhythm_slots, tempo, tempo_events, bar_ticks
from coco.music.theory import (Chord, MAJOR, MINOR, QUALITIES, chord_at, estimate_key,
                    histogram, correlation, MAJOR_PROFILE, MINOR_PROFILE)
from coco.rules.templates import GENRE_LABELS, MOOD_LABELS, template
from coco.rules.rhythm import pattern_cost


def key_distance(a, b):
    if a is None and b is None:
        return 0.
    if a is None or b is None:
        return 1.
    steps = ((a[0] - b[0]) * 7) % 12
    tonic = min(steps, 12 - steps) / 6
    # Explicit extension: unlike tonic-only distance, distinguish C major/C minor.
    return min(1., tonic + (.5 if a[1] != b[1] else 0))


def set_distance(a, b):
    return 1 - len(a & b) / len(a | b) if a or b else 0.


def instrumentation_distance(state, expected):
    """Require sounding parts across the fragment, not a token program/note."""
    actual = programs(state)
    missing = 0
    windows = list(range(0, state.end, bar_ticks(state)))
    for start in windows:
        fragment = state.copy()
        fragment.notes = [n for n in state.pitched if n.start < start + bar_ticks(state) and n.end > start]
        missing += len(expected - programs(fragment))
    coverage = missing / max(1, len(windows) * len(expected))
    return max(set_distance(actual, expected), coverage)


def symbolic_features(s: State):
    notes = s.pitched or s.notes
    key = estimate_key(s)
    total, occupied = rhythm_slots(s)
    scale = {(key[0] + p) % 12 for p in (MINOR if key[1] == "minor" else MAJOR)} if key else set(range(12))
    weights = [max(1, n.end - n.start) for n in notes]
    denom = sum(weights)
    bins = histogram(s)
    if key and any(bins):
        major = correlation(bins, [MAJOR_PROFILE[(i - key[0]) % 12] for i in range(12)])
        minor = correlation(bins, [MINOR_PROFILE[(i - key[0]) % 12] for i in range(12)])
        minor_score = .5 + .5 * math.tanh(5 * (minor - major))
    else:
        minor_score = .5
    by_part = defaultdict(list)
    for n in notes:
        by_part[n.track, n.channel].append(n)
    gates = []
    for group in by_part.values():
        onsets = sorted(set(n.start for n in group))
        next_onset = {v: onsets[i + 1] for i, v in enumerate(onsets[:-1])}
        for n in group:
            interval = next_onset.get(n.start, n.start + s.ppq) - n.start
            gates.append(min(1., (n.end - n.start) / max(1, interval)))
    offbeats = [(n.start % s.ppq) / s.ppq - .5 for n in notes
                if .45 <= (n.start % s.ppq) / s.ppq <= .85]
    return {
        "register": sum(n.pitch * w for n, w in zip(notes, weights)) / denom,
        "velocity": sum(n.velocity for n in notes) / len(notes),
        "density": len(occupied) / total,
        "gate": sum(gates) / max(1, len(gates)),
        "swing": max(0., sum(offbeats) / len(offbeats)) if offbeats else 0.,
        "minor": minor_score,
        "tension": sum(w for n, w in zip(notes, weights) if n.pitch % 12 not in scale) / denom,
        "polyphony": min(1., sum(n.end - n.start for n in notes) / max(1, s.end) / 4),
    }


FEATURE_SCALES = {"register": 24., "velocity": 64., "density": 1., "gate": 1.,
                  "swing": .3, "minor": 1., "tension": 1., "polyphony": 1.}


class TemplateScorer:
    """Lightweight rule-distance surrogate. NEVER call this an MTG probability."""
    name = "symbolic_template_surrogate"
    perceptual = False

    def __call__(self, state, targets):
        features = symbolic_features(state)
        result = {}
        for a in ("mood", "genre"):
            if a not in targets.active:
                result[a] = 0.
                continue
            desired = template(getattr(targets, a), a)["features"]
            errors = [min(1., abs(features[k] - v) / FEATURE_SCALES[k]) for k, v in desired.items()]
            result[a] = sum(errors) / len(errors)
        return result


class AudioScorer:
    """Every new candidate, including hard edits, gets fresh rendered-audio scores."""
    name = "mtg_jamendo_discogs_effnet"
    perceptual = True

    def __init__(self, tagger):
        self.tagger = tagger

    def __call__(self, state, targets):
        if not ({"mood", "genre"} & targets.active):
            return {"mood": 0., "genre": 0.}
        probabilities = self.tagger(state)
        result = {}
        for a, labels in (("mood", MOOD_LABELS), ("genre", GENRE_LABELS)):
            if a not in targets.active:
                result[a] = 0.
                continue
            values = probabilities.get(a, {})
            if set(values) != set(labels):
                raise ValueError(f"Tagger must return exactly {len(labels)} {a} probabilities")
            for label, value in values.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid tagger probability: {a}/{label}")
            result[a] = 1 - sum(values[v] for v in getattr(targets, a)) / len(getattr(targets, a))
        return result


@dataclass
class Evaluation:
    costs: dict
    observed: dict
    local_distance: float
    global_distance: float
    objective: float


def piano_roll_distance(a: State, b: State):
    """Exact piecewise-constant velocity piano roll, without allocating T x 128.

    Percussion is included. Overlapping same-pitch notes use max velocity, as a
    piano roll cannot distinguish MIDI channels. Ticks are the shared time grid.
    """
    if a.ppq != b.ppq:
        raise ValueError("Distances require the same PPQ")
    events = defaultdict(list)
    for side, state in enumerate((a, b)):
        for i, n in enumerate(state.notes):
            events[n.pitch].extend([(n.start, side, i, n.velocity), (n.end, side, i, 0)])
    diff, baseline = 0., 0.
    for times in events.values():
        active = [{}, {}]
        previous, va, vb = 0, 0, 0
        for tick, side, i, velocity in sorted(times):
            diff += (tick - previous) * abs(va - vb)
            baseline += (tick - previous) * vb
            if velocity:
                active[side][i] = velocity
            else:
                active[side].pop(i, None)
            va = max(active[0].values(), default=0)
            vb = max(active[1].values(), default=0)
            previous = tick
    return diff / max(1., baseline)


class Evaluator:
    def __init__(self, original, targets, config, soft_scorer=None):
        self.original, self.targets, self.config = original, targets, config
        self.soft = soft_scorer or TemplateScorer()
        self.cache = {}
        vocabulary = [Chord(root, q) for root in range(12) for q in QUALITIES
                      if q not in {"maj", "min", "min7"}]
        # Include slash bass targets explicitly in the estimator's vocabulary.
        self.vocabulary = list(dict.fromkeys(targets.chord_progression + vocabulary))

    def __call__(self, s):
        cache_key = fingerprint(s)
        if cache_key in self.cache:
            return self.cache[cache_key]
        t = self.targets
        key = estimate_key(s)
        windows = t.windows(s)
        melody_tracks = {index for index, events in enumerate(s.events)
                         if any(m.type == "track_name" and m.name == "Explicit user melody" for _, m in events)}
        harmony = s.copy()
        harmony.notes = [n for n in s.notes if n.track not in melody_tracks]
        recognized = [chord_at(harmony, start, end, self.vocabulary) for start, end, _ in windows]
        evidence = [{pc for pc, energy in enumerate(histogram(harmony, start, end)) if energy > 0}
                    for start, end, _ in windows]
        mismatches = [c is None or c.pcs != target.pcs or not target.pcs <= present or
                      (target.bass is not None and c.bass != target.bass)
                      for c, (_, _, target), present in zip(recognized, windows, evidence)]
        density_total, slots = rhythm_slots(s, scope=t.rhythm_scope)
        per_bar_counts = [sum(slot // 16 == bi for slot in slots) for bi in range(density_total // 16)]
        low = math.floor(16 * t.rhythmic_intensity + 1e-9)
        high = math.ceil(16 * t.rhythmic_intensity - 1e-9)
        distribution_error = max((max(low - count, count - high, 0) / 16 for count in per_bar_counts), default=0.)
        pattern_error = pattern_cost(s, t.rhythm_pattern, t.rhythmic_intensity) if t.rhythm_pattern else 0.
        actual_programs = programs(s)
        tempo_cost = max(min(1., abs(60000000 / v - t.tempo) / t.tempo) for _, v in tempo_events(s))
        costs = {
            "key": key_distance(key, t.key),
            "tempo": tempo_cost,
            "chord_progression": float(any(mismatches)) if self.config.chord_cost == "binary"
                else sum(mismatches) / len(mismatches),
            "rhythmic_intensity": max(abs(len(slots) / density_total - t.rhythmic_intensity), pattern_error, distribution_error),
            "instrumentation": instrumentation_distance(s, set(t.instrumentation)),
            **self.soft(s, t),
        }
        # Zero means inactive contribution, not a claim of measured target agreement.
        costs = {a: c if a in t.active else 0. for a, c in costs.items()}
        local = piano_roll_distance(s, self.original)
        components = [min(1., abs(tempo(s) - tempo(self.original)) / max(1., tempo(self.original))),
                      key_distance(key, estimate_key(self.original)),
                      set_distance(actual_programs, programs(self.original))]
        glob = sum(w * v for w, v in zip(self.config.gamma, components))
        objective = self.config.w_local * local + self.config.w_global * glob + sum(
            self.config.weights[a] * c for a, c in costs.items())
        result = Evaluation(costs, {"key": key, "tempo": tempo(s),
            "tempo_events": [60000000 / v for _, v in tempo_events(s)],
            "chords": [c.name if c else None for c in recognized],
            "chord_evaluation_scope": "accompaniment_excluding_explicit_melody" if melody_tracks else "all_pitched_notes",
            "rhythmic_intensity": len(slots) / density_total,
            "rhythmic_intensity_per_bar": [count / 16 for count in per_bar_counts],
            "rhythmic_distribution_cost": distribution_error,
            "rhythm_scope": t.rhythm_scope, "rhythmic_pattern": t.rhythm_pattern,
            "rhythmic_pattern_cost": pattern_error,
            "instrumentation": sorted(actual_programs), "features": symbolic_features(s)},
            local, glob, objective)
        self.cache[cache_key] = result
        return result
