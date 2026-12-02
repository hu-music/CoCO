"""PPQ MIDI event model; preserve non-note events unless explicitly edited."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
import hashlib
import io
import math

import mido


@dataclass(frozen=True)
class Note:
    track: int
    channel: int
    pitch: int
    start: int
    end: int
    velocity: int


@dataclass
class State:
    ppq: int
    notes: list[Note]
    events: list[list[tuple[int, object]]]
    end: int
    midi_type: int = 1

    def copy(self):
        return State(self.ppq, list(self.notes), [list(t) for t in self.events],
                     self.end, self.midi_type)

    @property
    def pitched(self):
        return [n for n in self.notes if n.channel != 9]


def load(source) -> State:
    midi = source if isinstance(source, mido.MidiFile) else mido.MidiFile(source)
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Only synchronous type 0/1 PPQ MIDI is supported (not SMPTE/type 2)")
    notes, events, end = [], [], 0
    for ti, track in enumerate(midi.tracks):
        tick, pending, other = 0, defaultdict(deque), []
        for message in track:
            if not isinstance(message.time, int) or message.time < 0:
                raise ValueError("Invalid MIDI delta time")
            tick += message.time
            if message.type == "note_on" and message.velocity > 0:
                pending[message.channel, message.note].append((tick, message.velocity))
            elif message.type in ("note_on", "note_off"):
                q = pending[message.channel, message.note]
                if not q:
                    raise ValueError("Unmatched note-off; repair the input MIDI first")
                start, velocity = q.popleft()
                notes.append(Note(ti, message.channel, message.note, start,
                                  max(start + 1, tick), velocity))
            elif message.type != "end_of_track":
                other.append((tick, message.copy(time=0)))
        if any(pending.values()):
            raise ValueError("Unclosed note-on; repair the input MIDI first")
        events.append(other)
        end = max(end, tick)
    if not notes:
        raise ValueError("Input MIDI contains no notes")
    return State(midi.ticks_per_beat, notes, events, max(end, max(n.end for n in notes)), midi.type)


def canonical(state: State) -> State:
    """Remove coincident duplicate events and truncate overlaps introduced by edits."""
    s = state.copy()
    groups = defaultdict(list)
    for n in s.notes:
        if not (0 <= n.pitch <= 127 and 0 <= n.channel <= 15 and 1 <= n.velocity <= 127):
            raise ValueError("Out-of-range MIDI note")
        groups[n.channel, n.pitch].append(n)
    result = []
    for group in groups.values():
        unique = {}
        for n in group:
            old = unique.get(n.start)
            if old is None or (n.velocity, n.end) > (old.velocity, old.end):
                unique[n.start] = n
        ordered = sorted(unique.values(), key=lambda n: n.start)
        for i, n in enumerate(ordered):
            end = min(n.end, ordered[i + 1].start) if i + 1 < len(ordered) else n.end
            if end > n.start:
                result.append(replace(n, end=end))
    s.notes = sorted(result, key=lambda n: (n.start, n.track, n.channel, n.pitch))
    s.end = max(s.end, max((n.end for n in s.notes), default=0))
    return s


def to_midi(state: State) -> mido.MidiFile:
    state = canonical(state)
    count = max(len(state.events), max((n.track + 1 for n in state.notes), default=1))
    midi = mido.MidiFile(type=0 if count == 1 else 1, ticks_per_beat=state.ppq)
    by_track = defaultdict(list)
    for n in state.notes:
        by_track[n.track].extend([
            (n.start, 2, mido.Message("note_on", channel=n.channel, note=n.pitch, velocity=n.velocity)),
            (n.end, 0, mido.Message("note_off", channel=n.channel, note=n.pitch, velocity=0))])
    for ti in range(count):
        timed = [(tick, 1, msg) for tick, msg in state.events[ti]] if ti < len(state.events) else []
        timed += by_track[ti]
        timed.sort(key=lambda x: (x[0], x[1]))
        track, previous = mido.MidiTrack(), 0
        for tick, _, msg in timed:
            track.append(msg.copy(time=tick - previous))
            previous = tick
        track.append(mido.MetaMessage("end_of_track", time=max(0, state.end - previous)))
        midi.tracks.append(track)
    return midi


def fingerprint(state: State) -> str:
    out = io.BytesIO()
    to_midi(state).save(file=out)
    return hashlib.sha256(out.getvalue()).hexdigest()


def tempo_events(s: State):
    ordered = sorted((tick, ti, order, msg.tempo) for ti, track in enumerate(s.events)
                     for order, (tick, msg) in enumerate(track) if msg.type == "set_tempo")
    effective = {}
    for tick, _, _, value in ordered:
        effective[tick] = value
    values = sorted(effective.items())
    if not values or values[0][0] > 0:
        values.insert(0, (0, 500000))
    return values


def tempo(s: State) -> float:
    return 60000000 / tempo_events(s)[0][1]


def programs(s: State) -> set[int]:
    channel_programs = defaultdict(lambda: [(0, -1, -1, 0)])
    for ti, track in enumerate(s.events):
        for order, (tick, msg) in enumerate(track):
            if msg.type == "program_change" and msg.channel != 9:
                channel_programs[msg.channel].append((tick, ti, order, msg.program))
    result = set()
    for n in s.pitched:
        prior = [p for t, _, _, p in sorted(channel_programs[n.channel]) if t <= n.start]
        result.add(prior[-1] if prior else 0)
    return result


def bar_ticks(s: State) -> int:
    signatures = [(t, msg) for track in s.events for t, msg in track if msg.type == "time_signature"]
    ratios = {(m.numerator, m.denominator) for _, m in signatures}
    if len(ratios) > 1:
        raise ValueError("Changing meter is unsupported; split the MIDI into constant-meter fragments")
    num, den = next(iter(ratios), (4, 4))
    return max(1, round(s.ppq * num * 4 / den))


def rhythm_slots(s: State, steps=16, scope="all") -> tuple[int, set[int]]:
    """Occupied quantized onset positions / total positions (all sounding parts)."""
    bar = bar_ticks(s)
    bars = max(1, math.ceil(s.end / bar))
    total = bars * steps
    if scope not in {"all", "drums", "pitched"}:
        raise ValueError("Rhythm scope must be all, drums, or pitched")
    selected = s.notes if scope == "all" else [n for n in s.notes if (n.channel == 9) == (scope == "drums")]
    slots = {min(total - 1, max(0, round(n.start / bar * steps))) for n in selected}
    return total, slots
