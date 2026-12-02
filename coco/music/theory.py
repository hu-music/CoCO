"""Explicit key/chord parsing, note-based estimators, General MIDI vocabulary."""

from dataclasses import dataclass
import math
import re

from coco.music.midi import State

PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
MAJOR_PROFILE = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR_PROFILE = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
QUALITIES = {"": (0, 4, 7), "maj": (0, 4, 7), "m": (0, 3, 7),
             "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
             "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7),
             "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
             "m7": (0, 3, 7, 10), "min7": (0, 3, 7, 10),
             "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10),
             "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
             "9": (0, 2, 4, 7, 10), "maj9": (0, 2, 4, 7, 11),
             "m9": (0, 2, 3, 7, 10), "add9": (0, 2, 4, 7)}


def pitch_class(text: str) -> int:
    m = re.fullmatch(r"([A-Ga-g])([#b]?)", text)
    if not m:
        raise ValueError(f"Invalid tonic {text!r}")
    return (PCS[m[1].upper()] + {"": 0, "#": 1, "b": -1}[m[2]]) % 12


def parse_key(text: str) -> tuple[int, str]:
    if not isinstance(text, str):
        raise ValueError("key must be a string such as 'C major' or 'A minor'")
    m = re.fullmatch(r"\s*([A-Ga-g][#b]?)\s*(major|minor|maj|min|m)?\s*", text)
    if not m:
        raise ValueError(f"Unsupported key {text!r}")
    return pitch_class(m[1]), "minor" if m[2] in {"minor", "min", "m"} else "major"


@dataclass(frozen=True)
class Chord:
    root: int
    quality: str
    bass: int | None = None

    @property
    def pcs(self):
        return frozenset((self.root + n) % 12 for n in QUALITIES[self.quality])

    @property
    def name(self):
        return NAMES[self.root] + self.quality + ("/" + NAMES[self.bass] if self.bass is not None else "")


def parse_chord(text: str, key: tuple[int, str] | None = None) -> Chord:
    if not isinstance(text, str):
        raise ValueError("Chord symbols must be strings")
    text = text.strip().replace("♯", "#").replace("♭", "b")
    roman = re.fullmatch(r"([b#]?)([ivIV]+)(.*)", text)
    if roman:
        if key is None:
            raise ValueError("Roman-numeral chords require a key")
        numeral = roman[2]
        degrees = {"I": 0, "II": 1, "III": 2, "IV": 3, "V": 4, "VI": 5, "VII": 6}
        if numeral.upper() not in degrees:
            raise ValueError(f"Invalid Roman numeral {text}")
        scale = MINOR if key[1] == "minor" else MAJOR
        root = (key[0] + scale[degrees[numeral.upper()]] + {"": 0, "b": -1, "#": 1}[roman[1]]) % 12
        suffix = roman[3]
        quality = ("m" if numeral.islower() else "") + suffix
        quality = {"mmaj7": "maj7", "mmin7": "min7"}.get(quality, quality)
        if quality not in QUALITIES:
            raise ValueError(f"Unsupported Roman chord quality {text}")
        return Chord(root, quality)
    m = re.fullmatch(r"([A-Ga-g][#b]?)([^/]*)(?:/([A-Ga-g][#b]?))?", text)
    if not m or m[2] not in QUALITIES:
        raise ValueError(f"Unsupported chord {text!r}; use e.g. C, Am, G7, Fmaj7, Dm7/G")
    return Chord(pitch_class(m[1]), m[2], pitch_class(m[3]) if m[3] else None)


def histogram(s: State, start=0, end=None):
    end = s.end if end is None else end
    bins = [0.] * 12
    for n in s.pitched:
        overlap = min(n.end, end) - max(n.start, start)
        if overlap > 0:
            bins[n.pitch % 12] += overlap * n.velocity / 127
    return bins


def correlation(a, b):
    aa, bb = sum(a) / len(a), sum(b) / len(b)
    numerator = sum((x - aa) * (y - bb) for x, y in zip(a, b))
    denominator = math.sqrt(sum((x - aa)**2 for x in a) * sum((y - bb)**2 for y in b))
    return numerator / denominator if denominator else 0.


def estimate_key(s: State):
    bins = histogram(s)
    if not any(bins):
        return None
    ranked = []
    for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        for root in range(12):
            score = correlation(bins, [profile[(i - root) % 12] for i in range(12)])
            ranked.append((score, root, mode))
    _, root, mode = max(ranked)
    return root, mode


def nearest(pitch: int, pcs, direction=0) -> int:
    choices = [p for p in range(max(0, pitch - 12), min(127, pitch + 12) + 1) if p % 12 in pcs]
    return min(choices, key=lambda p: (abs(p - pitch), -direction * (p - pitch), p))


def chord_at(s: State, start: int, end: int, vocabulary: list[Chord]):
    bins = histogram(s, start, end)
    if not any(bins):
        return None
    # Weighted pitch-class intersection/union, plus missing-tone penalty.
    active = {i for i, v in enumerate(bins) if v > max(bins) * .05}
    bass_notes = [n.pitch for n in s.pitched if n.start < end and n.end > start]
    bass = min(bass_notes) % 12 if bass_notes else None
    def score(c):
        inside = sum(bins[i] for i in c.pcs) / sum(bins)
        coverage = len(active & c.pcs) / len(c.pcs)
        return (inside + coverage - .03 * len(c.pcs)
                + (.1 if c.bass is not None and c.bass == bass else 0))
    return max(vocabulary, key=score)


# The numeric API is zero-based GM (0=piano, 127=gunshot).
GM_NAMES = """acoustic grand piano|bright acoustic piano|electric grand piano|honky tonk piano|electric piano 1|electric piano 2|harpsichord|clavinet|celesta|glockenspiel|music box|vibraphone|marimba|xylophone|tubular bells|dulcimer|drawbar organ|percussive organ|rock organ|church organ|reed organ|accordion|harmonica|tango accordion|acoustic guitar nylon|acoustic guitar steel|electric guitar jazz|electric guitar clean|electric guitar muted|overdriven guitar|distortion guitar|guitar harmonics|acoustic bass|electric bass finger|electric bass pick|fretless bass|slap bass 1|slap bass 2|synth bass 1|synth bass 2|violin|viola|cello|contrabass|tremolo strings|pizzicato strings|orchestral harp|timpani|string ensemble 1|string ensemble 2|synthstrings 1|synthstrings 2|choir aahs|voice oohs|synth voice|orchestra hit|trumpet|trombone|tuba|muted trumpet|french horn|brass section|synthbrass 1|synthbrass 2|soprano sax|alto sax|tenor sax|baritone sax|oboe|english horn|bassoon|clarinet|piccolo|flute|recorder|pan flute|blown bottle|shakuhachi|whistle|ocarina|lead 1 square|lead 2 sawtooth|lead 3 calliope|lead 4 chiff|lead 5 charang|lead 6 voice|lead 7 fifths|lead 8 bass lead|pad 1 new age|pad 2 warm|pad 3 polysynth|pad 4 choir|pad 5 bowed|pad 6 metallic|pad 7 halo|pad 8 sweep|fx 1 rain|fx 2 soundtrack|fx 3 crystal|fx 4 atmosphere|fx 5 brightness|fx 6 goblins|fx 7 echoes|fx 8 sci fi|sitar|banjo|shamisen|koto|kalimba|bag pipe|fiddle|shanai|tinkle bell|agogo|steel drums|woodblock|taiko drum|melodic tom|synth drum|reverse cymbal|guitar fret noise|breath noise|seashore|bird tweet|telephone ring|helicopter|applause|gunshot""".split("|")
assert len(GM_NAMES) == 128
GM_ALIASES = {"piano": 0, "guitar": 24, "bass": 32, "strings": 48, "saxophone": 65,
              "sax": 65, "synth": 80, "organ": 16, "harp": 46}


def parse_program(value):
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 127:
        return value
    if isinstance(value, str):
        name = re.sub(r"[-_]+", " ", value.lower()).strip()
        if name in GM_ALIASES:
            return GM_ALIASES[name]
        if name in GM_NAMES:
            return GM_NAMES.index(name)
    raise ValueError(f"Unknown instrument {value!r}; use a GM name or integer 0..127")
