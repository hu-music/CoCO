"""Expand one four-bar seed into numbered sections with independent constraints."""

from dataclasses import asdict, dataclass, replace
import json
import math
import re

import mido

from coco.music.midi import State, bar_ticks, canonical, tempo, to_midi
from coco.music.theory import MAJOR, MINOR, NAMES, QUALITIES, estimate_key, parse_key
from coco.ismo.optimizer import Config, optimize
from coco.music.preprocess import crop_bars
from coco.ismo.scoring import Evaluator
from coco.ismo.targets import ATTRIBUTES, Targets
from coco.music.melody import FixedMelody

ALIASES = {
    "key": "key", "tempo": "tempo", "bpm": "tempo",
    "instrument": "instrumentation", "instruments": "instrumentation", "instrumentation": "instrumentation",
    "chord": "chord_progression", "chords": "chord_progression", "chordprogression": "chord_progression",
    "rhythmicintensity": "rhythmic_intensity", "rhythmintensity": "rhythmic_intensity",
    "mood": "mood", "genre": "genre", "chordbeats": "chord_beats",
}

# Representative engineering settings, not uniquely correct musical definitions.
TEMPO_WORDS = {"adagio": 70, "allegro": 132, "andante": 92, "grave": 40,
               "largo": 50, "moderato": 108, "prestissimo": 208, "presto": 184,
               "vivace": 160, "slow": 70, "fast": 150, "midrange": 110}


def tempo_value(value):
    if not isinstance(value, str):
        return value
    word = re.sub(r"[\s_-]", "", value.strip().lower())
    if word in TEMPO_WORDS:
        return TEMPO_WORDS[word]
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:bpm)?\s*", value, re.I)
    if not match:
        raise ValueError(f"Unknown tempo description {value!r}")
    return float(match[1])


def section_index(key):
    if not isinstance(key, str):
        return None
    match = re.fullmatch(r"section[ _-]*(\d+)", key.strip(), re.I)
    if not match:
        return None
    value = int(match[1])
    if not 1 <= value <= 128:
        raise ValueError("Section indices must be 1..128")
    return value


def merge_unique(destination, incoming):
    for key, value in incoming.items():
        if key in destination:
            raise ValueError(f"Duplicate field {key!r}")
        destination[key] = value


def attributes(data):
    if isinstance(data, list):
        merged = {}
        for item in data:
            merge_unique(merged, attributes(item))
        return merged
    if not isinstance(data, dict):
        raise ValueError("Section attributes must be an object or list of attribute objects")
    normalized = {}
    for key, value in data.items():
        token = re.sub(r"[ _-]", "", key).lower()
        name = ALIASES.get(token)
        if name is None:
            raise ValueError(f"Unknown attribute {key!r}")
        merge_unique(normalized, {name: value})
    return normalized


def density(value):
    percentage = False
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"low", "medium", "high"}:
            return {"low": .2, "medium": .5, "high": .8}[token]
        if token.endswith("%"):
            value = float(token[:-1]) / 100
            percentage = True
        else:
            value = float(token)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Rhythmic intensity must be 0..1, 0..100, a percentage, or low/medium/high")
    if value > 1 and not percentage:
        value /= 100
    if not 0 <= value <= 1:
        raise ValueError("Rhythmic intensity must be in 0..1 or 0..100")
    return float(value)


def normalize_request(data, seed):
    result = dict(data)
    if "tempo" in result:
        result["tempo"] = tempo_value(result["tempo"])
    if "rhythmic_intensity" in result:
        raw = result["rhythmic_intensity"]
        if isinstance(raw, dict):
            raw = dict(raw)
            if "density" in raw:
                raw["density"] = density(raw["density"])
            result["rhythmic_intensity"] = raw
        else:
            result["rhythmic_intensity"] = density(raw)
    if "chord_progression" in result:
        chords = result["chord_progression"]
        if isinstance(chords, str):
            text = chords.strip()
            parts = re.split(r"\s*[-,]\s*", text)
            chords = parts if all(re.fullmatch(r"[#b]?[1-7][#b]?[A-Za-z0-9]*", p) for p in parts) else text.split(",")
        if not isinstance(chords, list) or not chords:
            raise ValueError("Chord Progression must be a nonempty sequence")
        key = parse_key(result["key"]) if "key" in result else (estimate_key(seed) or (0, "major"))
        scale = MINOR if key[1] == "minor" else MAJOR
        converted = []
        for chord in chords:
            if isinstance(chord, bool):
                raise ValueError("Invalid numeric chord degree")
            numeric = re.fullmatch(r"([#b]?)([1-7])([#b]?)([A-Za-z0-9]*)", str(chord).strip())
            if numeric:
                degree = int(numeric[2])
                if not 1 <= degree <= 7:
                    raise ValueError("Numeric chord degrees must be 1..7")
                if numeric[1] and numeric[3]:
                    raise ValueError(f"Ambiguous chord accidental {chord!r}")
                suffix = numeric[4]
                if suffix not in QUALITIES:
                    raise ValueError(f"Unsupported chord quality in {chord!r}")
                accidental = {"": 0, "#": 1, "b": -1}[numeric[1] or numeric[3]]
                # CSV distinguishes 3 from 3m: absent suffix means a major chord.
                converted.append(NAMES[(key[0] + scale[degree - 1] + accidental) % 12] + suffix)
            else:
                converted.append(chord.strip() if isinstance(chord, str) else chord)
        result["chord_progression"] = converted
        # Without explicit durations, spread the complete progression over 4 bars.
        result.setdefault("chord_beats", 4 * bar_ticks(seed) / seed.ppq / len(converted))
    return result


class RelaxedParser:
    """Restricted data parser for unquoted keys/values and wrapper objects.

    No eval, imports, calls, comments, or arbitrary natural-language interpretation.
    A wrapper {section 1: {...}, {Chord Progression: ...}} merges the second
    attribute object into that one section, matching the user's pasted notation.
    """
    def __init__(self, text):
        self.text, self.pos = text, 0

    def whitespace(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def peek(self):
        self.whitespace()
        return self.text[self.pos:self.pos + 1]

    def take(self, char):
        if self.peek() != char:
            raise ValueError(f"Expected {char!r} at text position {self.pos}")
        self.pos += 1

    def value(self):
        char = self.peek()
        if char == "{":
            return self.object()
        if char == "[":
            self.take("[")
            values = []
            while self.peek() != "]":
                values.append(self.value())
                if self.peek() != ",":
                    break
                self.take(",")
            self.take("]")
            return values
        if char == '"':
            value, end = json.JSONDecoder().raw_decode(self.text, self.pos)
            self.pos = end
            return value
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in "{}[],:\n\r":
            self.pos += 1
        token = self.text[start:self.pos].strip()
        if not token or token == "...":
            raise ValueError(f"Missing value at text position {start}; remove placeholder '...'")
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", token):
            return float(token) if "." in token else int(token)
        return {"null": None, "true": True, "false": False}.get(token, token)

    def object(self):
        self.take("{")
        result = {}
        while self.peek() != "}":
            if self.peek() == "{":
                extra = self.object()
                sections = [k for k in result if section_index(k) is not None]
                if len(sections) == 1 and all(section_index(k) is None for k in extra):
                    merge_unique(result[sections[0]], extra)
                else:
                    merge_unique(result, extra)
            else:
                if self.peek() == '"':
                    key = self.value()
                else:
                    start = self.pos
                    while self.pos < len(self.text) and self.text[self.pos] not in ":{}[],":
                        self.pos += 1
                    key = self.text[start:self.pos].strip()
                if not isinstance(key, str) or not key:
                    raise ValueError("Attribute names must be strings")
                self.take(":")
                merge_unique(result, {key: self.value()})
            if self.peek() != ",":
                break
            self.take(",")
        self.take("}")
        return result


def parse_inline_request(text):
    if text.lstrip().startswith(("{", "[")):
        return None
    result = {}
    names = r"rhythmic[ _]+intensity|rhythm[ _]+intensity|chord[ _]+progression|instrumentation|instruments?|key|tempo|bpm|mood|genre"
    for clause in text.strip().split(";"):
        clause = clause.strip()
        if not clause:
            continue
        match = re.fullmatch(r"section\s*(\d+)\s*:\s*(.+)", clause, re.I)
        label, body = ("section " + match[1], match[2]) if match else (None, clause)
        ordinal = re.fullmatch(r"(low|medium|high)\s+rhythmic\s+intensity\.?", body, re.I)
        if ordinal:
            item = {"rhythmic intensity": ordinal[1].lower()}
        else:
            field = re.fullmatch(r"(" + names + r")(?:\s*:\s*|\s+)(.+)", body, re.I)
            if not field:
                return None
            name, value = field[1], field[2].strip()
            if value.startswith("["):
                parser = RelaxedParser(value)
                value = parser.value()
                if parser.peek():
                    raise ValueError("Unexpected text after attribute list")
            elif re.sub(r"[ _-]", "", name).lower() in {"instrument", "instruments", "instrumentation"}:
                value = [v.strip() for v in value.split(",")]
            item = {name: value}
        if label:
            merge_unique(result.setdefault(label, {}), item)
        else:
            merge_unique(result, item)
    return result or None


def parse_request(text):
    inline = parse_inline_request(text)
    if inline is not None:
        return inline
    def unique_pairs(pairs):
        value = {}
        for key, item in pairs:
            merge_unique(value, {key: item})
        return value
    try:
        value = json.loads(text, object_pairs_hook=unique_pairs)
    except json.JSONDecodeError:
        parser = RelaxedParser(text)
        value = parser.value()
        if parser.peek():
            raise ValueError(f"Unexpected text at position {parser.pos}")
    if not isinstance(value, dict):
        raise ValueError("Target request must be an object")
    return value


def is_section_request(data):
    return any(k.lower() == "sections" or section_index(k) is not None for k in data)


@dataclass
class SectionPlan:
    global_attributes: dict
    sections: dict[int, dict]

    @classmethod
    def from_dict(cls, data):
        global_values, sections = {}, {}
        def add(index, value):
            if not isinstance(index, int) or isinstance(index, bool) or not 1 <= index <= 128 or index in sections:
                raise ValueError("Section indices must be unique integers in 1..128")
            sections[index] = attributes(value)
        for key, value in data.items():
            index = section_index(key)
            if index is not None:
                add(index, value)
            elif key.lower() == "sections":
                if isinstance(value, dict):
                    for label, item in value.items():
                        index = int(label) if label.isdigit() else section_index(label)
                        add(index, item)
                elif isinstance(value, list):
                    for index, item in enumerate(value, 1):
                        add(index, item)
                else:
                    raise ValueError("sections must be a mapping or a list")
            elif key.lower() == "global":
                merge_unique(global_values, attributes(value))
            else:
                merge_unique(global_values, attributes({key: value}))
        if not sections:
            raise ValueError("At least one numbered section is required")
        return cls(global_values, sections)

    @property
    def count(self):
        return max(self.sections)


def prepare_seed(initial):
    bar = bar_ticks(initial)
    if not 3 * bar < initial.end <= 4 * bar:
        raise ValueError("Section input must be one 4-bar fragment; trim longer MIDI explicitly")
    seed = canonical(initial)
    seed.end = 4 * bar  # Keep the rest at the end of the fourth bar.
    # Each repeated fragment starts independently, including implicit MIDI defaults.
    channels = sorted({n.channel for n in seed.notes})
    defaults = []
    for channel in channels:
        defaults += [(0, mido.Message("control_change", channel=channel, control=64, value=0)),
                     (0, mido.Message("pitchwheel", channel=channel, pitch=0))]
        if channel != 9:
            defaults.append((0, mido.Message("program_change", channel=channel, program=0)))
    if not any(t == 0 and m.type == "set_tempo" for track in seed.events for t, m in track):
        defaults.append((0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo(seed)))))
    seed.events[0] = defaults + seed.events[0]
    return seed


def join_sections(states):
    first = states[0]
    result = State(first.ppq, [], [[] for _ in range(max(len(s.events) for s in states))], 0)
    for index, state in enumerate(states, 1):
        offset = result.end
        channels = {n.channel for n in state.notes}
        if index > 1:
            channels |= {n.channel for n in states[index - 2].notes}
        for channel in sorted(channels):
            result.events[0] += [
                (offset, mido.Message("control_change", channel=channel, control=64, value=0)),
                (offset, mido.Message("control_change", channel=channel, control=123, value=0))]
        result.notes += [replace(n, start=n.start + offset, end=n.end + offset) for n in state.notes]
        for ti, events in enumerate(state.events):
            result.events[ti] += [(tick + offset, msg.copy()) for tick, msg in events
                                 if tick < state.end or index == len(states)]
        result.events[0].append((offset, mido.MetaMessage("marker", text=f"Section {index}")))
        result.end += state.end
    for channel in sorted({n.channel for s in states for n in s.notes}):
        result.events[0] += [
            (result.end, mido.Message("control_change", channel=channel, control=64, value=0)),
            (result.end, mido.Message("control_change", channel=channel, control=123, value=0))]
    return canonical(result)


def effective_targets(seed, plan, index):
    request = normalize_request({**plan.global_attributes, **plan.sections.get(index, {})}, seed)
    return request, Targets.from_partial(request, seed)


def verify_sections(output, seed, plan, config, soft_scorer=None):
    if output.end != seed.end * plan.count:
        raise RuntimeError("Output section length is incorrect")
    rows = []
    for index in range(1, plan.count + 1):
        request, targets = effective_targets(seed, plan, index)
        fragment = crop_bars(output, (index - 1) * 4, 4)
        measured = Evaluator(seed, targets, config, soft_scorer)(fragment)
        unmet = {a: {"cost": measured.costs[a], "tolerance": config.tolerances[a]}
                 for a in targets.active if measured.costs[a] > config.tolerances[a] + 1e-12}
        rows.append({"section": index, "bars": [4 * index - 3, 4 * index],
            "request": request, "active_attributes": sorted(targets.active),
            "observed": measured.observed, "costs": measured.costs, "unmet": unmet})
    return rows


def optimize_sections(initial, plan, config=None, soft_scorer=None, melody=None):
    config = config or Config()
    seed = prepare_seed(initial)
    states, records = [], []
    for index in range(1, plan.count + 1):
        request, targets = effective_targets(seed, plan, index)
        projection = FixedMelody(seed,melody,targets.instrumentation[0],(index-1)*16) if melody else None
        state, report = optimize(seed, targets, config, soft_scorer,projection)
        states.append(state)
        records.append({"section": index, "bars": [4 * index - 3, 4 * index],
                        "request": request, "optimization": report})
    output = join_sections(states)
    verified = verify_sections(output, seed, plan, config, soft_scorer)
    unmet = {f"section_{row['section']}.{a}": v for row in verified for a, v in row["unmet"].items()}
    return output, {
        "mode": "numbered_four_bar_sections", "source_bars": 4,
        "section_count": plan.count, "output_bars": plan.count * 4,
        "sections_reuse_same_initial_fragment": True,
        "global_attributes": plan.global_attributes, "config": asdict(config),
        "soft_backend": records[0]["optimization"]["soft_backend"],
        "all_configured_targets_satisfied": not unmet, "unmet": unmet,
        "stop_reason": "all_sections_satisfied" if not unmet else "section_constraints_unmet",
        "initial": {"objective": sum(r["optimization"]["initial"]["objective"] for r in records)},
        "final": {"objective": sum(r["optimization"]["final"]["objective"] for r in records)},
        "objective_scope": "sum_of_independent_section_objectives",
        "sections": records, "verified_sections": verified,
        "perceptual_alignment_guaranteed": False,
    }
