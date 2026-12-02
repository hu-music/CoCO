"""Bar slicing adapted from project_code/separate.py, without fixed 768-frame assumptions."""

from dataclasses import replace

from coco.music.midi import State, bar_ticks, canonical


def crop_bars(s: State, start_bar=0, bars=8):
    if (isinstance(start_bar, bool) or not isinstance(start_bar, int) or start_bar < 0
            or isinstance(bars, bool) or not isinstance(bars, int) or bars < 1):
        raise ValueError("start_bar must be a nonnegative integer and bars a positive integer")
    bar = bar_ticks(s)
    start, end = start_bar * bar, (start_bar + bars) * bar
    if end > s.end:
        raise ValueError("Requested bars exceed MIDI length; choose a shorter fragment")
    notes = [replace(n, start=max(n.start, start) - start, end=min(n.end, end) - start)
             for n in s.notes if n.start < end and n.end > start]
    if not notes:
        raise ValueError("Requested fragment contains no notes")
    events = [[] for _ in s.events]
    carried = [[] for _ in s.events]
    latest = {}
    state_meta = {"set_tempo", "time_signature", "key_signature"}
    descriptive = {"track_name", "instrument_name", "copyright"}
    for ti, track in enumerate(s.events):
        for order, (tick, msg) in enumerate(track):
            if start <= tick < end:
                events[ti].append((tick - start, msg.copy()))
            elif tick < start:
                identity = None
                if msg.type in state_meta:
                    identity = (msg.type,)
                elif msg.type in descriptive:
                    identity = (ti, msg.type)
                elif hasattr(msg, "channel"):
                    identity = (msg.type, msg.channel, getattr(msg, "control", None), getattr(msg, "note", None))
                elif msg.type == "sysex":
                    carried[ti].append((tick, order, msg.copy()))
                if identity is not None:
                    item = (tick, ti, order, msg)
                    if identity not in latest or item[:3] > latest[identity][:3]:
                        latest[identity] = item
    for tick, ti, order, msg in latest.values():
        carried[ti].append((tick, order, msg.copy()))
    for ti, prefix in enumerate(carried):
        # Preserve bank/program initialization order; boundary events then win.
        events[ti] = [(0, msg) for _, _, msg in sorted(prefix, key=lambda item: item[:2])] + events[ti]
    return canonical(State(s.ppq, notes, events, end - start, s.midi_type))
