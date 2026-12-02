"""Named drum patterns adapted from project_code/Untitled1.ipynb, cell 0.

The source's named-pattern idea is retained, not its broken delta-time writer.
Positions/durations below are in sixteenth-note units within a 4/4 bar. Shuffle
uses fractional positions to preserve triplet timing rather than straightening it.
"""

from dataclasses import replace
import math

from coco.music.midi import Note, bar_ticks, canonical, rhythm_slots

# step, GM drum note, duration in sixteenth units, accent multiplier
PATTERNS = {
    "Basic Rock Beat": [(0, 36, 1, 1.), (8, 36, 1, .95), (4, 38, 1, 1.), (12, 38, 1, 1.)]
        + [(i, 42, .6, .60 if i % 4 else .75) for i in range(0, 16, 2)],
    "Four on the Floor": [(i, 36, 1, 1.) for i in (0, 4, 8, 12)]
        + [(i, 42, .6, .65) for i in (2, 6, 10, 14)] + [(i, 38, 1, .85) for i in (4, 12)],
    "Half-Time Shuffle": [(0, 36, 1, 1.), (6, 36, 1, .8), (8, 38, 1, 1.)]
        + [(i, 42, .6, .65) for i in (0, 8/3, 4, 20/3, 8, 32/3, 12, 44/3)],
    "Disco Beat": [(i, 36, 1, 1.) for i in (0, 4, 8, 12)]
        + [(i, 46, 1.3, .75) for i in (2, 6, 10, 14)] + [(i, 38, 1, .9) for i in (4, 12)],
    "Funk Groove": [(0, 36, 1, 1.), (7, 36, 1, .85), (10, 36, 1, .9),
                     (4, 38, 1, 1.), (12, 38, 1, 1.), (11, 38, .5, .4)]
        + [(i, 42, .5, .7 if i % 2 == 0 else .45) for i in (0, 2, 3, 6, 8, 10, 14, 15)],
    "Syncopated Beat": [(0, 36, 1, 1.), (6, 36, 1, .9), (11, 36, 1, .85),
                         (4, 38, 1, 1.), (14, 38, 1, .9)]
        + [(i, 42, .5, .6) for i in (0, 3, 6, 8, 10, 13, 15)],
}


def resolve_pattern(name):
    if not isinstance(name, str):
        raise ValueError("rhythmic pattern must be a string")
    normalized = name.lower().replace("-", " ").replace("_", " ")
    normalized = " ".join(normalized.split())
    aliases = {" ".join(k.lower().replace("-", " ").split()): k for k in PATTERNS}
    if normalized not in aliases:
        raise ValueError(f"Unknown rhythmic pattern {name!r}; choose one of {list(PATTERNS)}")
    return aliases[normalized]


def default_density(name):
    events = PATTERNS[resolve_pattern(name)]
    return len({round(step) for step, *_ in events}) / 16


def pattern_notes(s, name, density, variant=0):
    name = resolve_pattern(name)
    bar = bar_ticks(s)
    if bar != 4 * s.ppq:
        raise ValueError("Named drum patterns require 4/4; use density-only rhythm targets for other meters")
    bars = max(1, math.ceil(s.end / bar))
    total = bars * 16
    events = PATTERNS[name]
    core = {round(step) for step, *_ in events}
    # Density controls how many positions; pattern controls their priority/roles.
    ranked = sorted(range(total), key=lambda p: (
        (p % 16) not in core, (p % 16) % 4 != 0, (p % 16) % 2 != 0,
        p % 16, p // 16))
    active = set(ranked[:max(0, min(total, round(total * density)))])
    notes = []
    duration_scale = (.7, 1., 1.3, .85)[variant % 4]
    velocity_scale = (.85, 1., .95, 1.1)[variant % 4]
    for bi in range(bars):
        emitted = set()
        for step, pitch, duration, accent in events:
            slot = bi * 16 + round(step)
            if slot not in active:
                continue
            start = round((bi * 16 + step) * bar / 16)
            if start >= s.end:
                continue
            end = min(s.end, start + max(1, round(duration * duration_scale * bar / 16)))
            notes.append(Note(0, 9, pitch, start, end,
                              max(1, min(127, round(95 * accent * velocity_scale)))))
            emitted.add(slot)
        # Additional intensity is implemented as extra hi-hat positions, not faster BPM.
        for slot in sorted(p for p in active if p // 16 == bi and p not in emitted):
            start = round(slot * bar / 16)
            if start < s.end:
                notes.append(Note(0, 9, 42, start, min(s.end, start + max(1, round(bar / 32))),
                                  max(1, round(55 * velocity_scale))))
    return notes


def apply_pattern(s, name, density, variant=0):
    out = s.copy()
    out.notes = s.pitched + pattern_notes(s, name, density, variant)
    # A silent drum-only output is not a usable musical prompt.
    return canonical(out) if out.notes else s.copy()


def pattern_signature(s):
    total, _ = rhythm_slots(s, scope="drums")
    bar = bar_ticks(s)
    return {(min(total - 1, round(n.start / bar * 16)), n.pitch) for n in s.notes if n.channel == 9}


def pattern_cost(s, name, density):
    expected = s.copy()
    expected.notes = pattern_notes(s, name, density, 1)
    a, b = pattern_signature(s), pattern_signature(expected)
    return 1 - len(a & b) / max(1, len(a | b)) if a or b else 0.
