"""Executable attribute-specific edits; every proposal is a complete MIDI state."""

from dataclasses import replace

import mido

from coco.music.midi import Note, canonical, fingerprint, rhythm_slots, bar_ticks
from coco.music.theory import MAJOR, MINOR, estimate_key, nearest
from coco.ismo.scoring import symbolic_features
from coco.rules.templates import template
from coco.rules.rhythm import apply_pattern


def edit_tempo(s, bpm):
    out = s.copy()
    # MIDI ticks are metrical time; changing BPM alone changes playback speed.
    # Rescaling ticks as well would change note beats/density and double the edit.
    for i, events in enumerate(out.events):
        out.events[i] = [(tick, msg) for tick, msg in events if msg.type != "set_tempo"]
    out.events[0].append((0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
    return out


def edit_key(s, target, variant=0):
    out = s.copy()
    current = estimate_key(s) or target
    shift = (target[0] - current[0] + 6) % 12 - 6
    scale = {(target[0] + v) % 12 for v in (MINOR if target[1] == "minor" else MAJOR)}
    notes = []
    for n in out.notes:
        if n.channel == 9:
            notes.append(n)
            continue
        pitch = n.pitch + shift
        while pitch < 0:
            pitch += 12
        while pitch > 127:
            pitch -= 12
        pitch = nearest(pitch, scale, 1 if variant % 2 else -1)
        notes.append(replace(n, pitch=pitch))
    out.notes = notes
    out.events = [[(tick, msg) for tick, msg in track if msg.type != "key_signature"] for track in out.events]
    # The estimator reads actual notes; this event is only metadata for MIDI players.
    from coco.music.theory import NAMES
    name = NAMES[target[0]] + ("m" if target[1] == "minor" else "")
    # Mido has a finite enharmonic key spelling vocabulary.
    valid = {"C", "G", "D", "A", "E", "B", "F#", "C#", "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb",
             "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm"}
    aliases = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb",
               "Abm": "G#m", "Ebm": "D#m", "Bbm": "A#m"}
    if name not in valid:
        name = aliases.get(name, name)
    if name in valid:
        out.events[0].append((0, mido.MetaMessage("key_signature", key=name)))
    if variant >= 2:
        # A tonic anchor changes the pitch evidence rather than trusting metadata.
        pitched = [n for n in out.notes if n.channel != 9]
        if pitched:
            first = min(pitched, key=lambda n: n.start)
            root = nearest(48 if variant == 2 else 60, {target[0]})
            end = min(out.end, first.start + max(out.ppq, out.end // 2))
            out.notes.append(Note(first.track, first.channel, root, first.start,
                                  max(first.start + 1, end), 95 if variant == 2 else 115))
    return canonical(out)


def edit_instrumentation(s, target, variant=0):
    out = s.copy()
    parts = sorted({(n.track, n.channel) for n in s.pitched})
    channels = [c for c in range(16) if c != 9][:len(target)]
    # One dedicated channel per requested program, with actual sounding notes.
    out.events = [[(tick, msg) for tick, msg in track
                   if not (hasattr(msg, "channel") and msg.channel != 9)] for track in out.events]
    mapping = {part: i % len(target) for i, part in enumerate(parts)}
    mapped = [replace(n, channel=channels[mapping[n.track, n.channel]])
              for n in s.pitched]
    for i in range(len(target)):
        if not any(n.channel == channels[i] for n in mapped):
            if s.pitched:
                # Missing instruments get a real part, not an unused program event.
                # Give every missing instrument a part across the fragment, not
                # one token note that only satisfies a program-presence check.
                by_onset = {}
                for note in s.pitched:
                    by_onset.setdefault(note.start, []).append(note)
                source = s.pitched if variant else [
                    min(group, key=lambda n: n.pitch) if i % 2 else max(group, key=lambda n: n.pitch)
                    for _, group in sorted(by_onset.items())]
                mapped += [replace(n, channel=channels[i], velocity=max(1, round(n.velocity * .65)))
                           for n in source]
            else:
                mapped.append(Note(0, channels[i], 60, 0, max(1, s.ppq), 64))
    # Preserve channel expression on remapped existing parts, except bank selectors.
    seen = set()
    for ti, events in enumerate(s.events):
        for tick, msg in events:
            if not hasattr(msg, "channel") or msg.channel == 9 or msg.type == "program_change":
                continue
            if msg.type == "control_change" and msg.control in (0, 32):
                continue
            part = (ti, msg.channel)
            if part in mapping:
                remapped = msg.copy(channel=channels[mapping[part]])
                identity = (tick, str(remapped))
                if identity not in seen:
                    out.events[ti].append((tick, remapped))
                    seen.add(identity)
    for channel, program in zip(channels, target):
        out.events[0].append((0, mido.Message("program_change", channel=channel, program=program)))
    out.notes = [n for n in s.notes if n.channel == 9] + mapped
    return canonical(out)


def edit_chords(s, targets, variant=0, only_window=None):
    """Nearest-tone reharmonization, alternative voicings, and missing-tone filling.

    All pitched notes are in scope (not an inferred accompaniment-only track).
    Notes crossing chord boundaries are split; percussion is preserved.
    """
    out = s.copy()
    windows = targets.windows(s)
    notes = [n for n in s.notes if n.channel == 9]
    reference = min(s.pitched, key=lambda n: (n.start, n.pitch)) if s.pitched else Note(0, 0, 60, 0, s.ppq, 70)
    for index, (start, end, chord) in enumerate(windows):
        source = [n for n in s.pitched if n.start < end and n.end > start]
        if only_window is not None and index != only_window:
            notes.extend(replace(n, start=max(n.start, start), end=min(n.end, end)) for n in source)
            continue
        segment = []
        for n in source:
            pitch = nearest(n.pitch, chord.pcs, 1 if variant % 2 else -1)
            if variant == 2 and pitch < 116:
                pitch += 12
            elif variant == 3 and pitch >= 12:
                pitch -= 12
            segment.append(replace(n, pitch=pitch, start=max(n.start, start), end=min(n.end, end)))
        # A monophonic or silent segment still needs enough evidence for its chord.
        energy = {pc: sum((n.end - n.start) * n.velocity for n in segment if n.pitch % 12 == pc)
                  for pc in chord.pcs}
        # A vanishingly short/quiet third is not a meaningful voiced triad.
        weak = {pc for pc, value in energy.items() if value <= max(energy.values(), default=0) * .12}
        onset = min((n.start for n in segment), default=start)
        duration = max(1, min(end - onset, s.ppq * (2 if variant in (2, 4) else 1)))
        center = (48, 60, 67, 43, 55)[variant % 5]
        for pc in sorted(weak):
            velocity = max([72] + [n.velocity for n in segment if n.pitch % 12 == pc])
            segment.append(Note(reference.track, reference.channel, nearest(center, {pc}),
                                onset, onset + duration, velocity))
        if chord.bass is not None:
            lowest = min((n.pitch for n in segment), default=60)
            bass = max(p for p in range(128) if p % 12 == chord.bass and p < max(12, lowest))
            segment.append(Note(reference.track, reference.channel, bass, onset, end, 85))
        notes.extend(segment)
    out.notes = notes
    return canonical(out)


def edit_rhythm(s, target_density, variant=0, scope="all", chord_windows=None):
    """Distribute the onset budget across bars, with metrical accents and gaps."""
    out = s.copy()
    total, occupied = rhythm_slots(s, scope=scope)
    bars, bar = total // 16, bar_ticks(s)
    def in_scope(note):
        return scope == "all" or (note.channel == 9) == (scope == "drums")
    selected = [n for n in s.notes if in_scope(n)]
    minimum = 1 if scope == "all" or len(selected) == len(s.notes) else 0
    desired = max(minimum, min(total, round(target_density * total)))
    slot_of = lambda n: min(total - 1, max(0, round(n.start / bar * 16)))
    slot_tick = lambda slot: round(slot * bar / 16)
    patterns = (
        (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15),
        (0, 8, 6, 14, 2, 10, 4, 12, 3, 11, 7, 15, 1, 9, 5, 13),
        (0, 8, 4, 12, 3, 11, 7, 15, 2, 10, 6, 14, 1, 9, 5, 13),
        (0, 8, 4, 12, 2, 6, 10, 14, 3, 7, 11, 15, 1, 5, 9, 13))
    priority = {p: i for i, p in enumerate(patterns[variant % len(patterns)])}
    keep, wanted = set(), set()
    for bi in range(bars):
        # Integer rounding is shared across bars instead of accumulating at the start.
        count = (bi + 1) * desired // bars - bi * desired // bars
        existing = {slot for slot in occupied if slot // 16 == bi}
        kept = sorted(existing, key=lambda p: (priority[p % 16], p))[:count]
        keep.update(kept)
        empty = [bi * 16 + p for p in patterns[variant % len(patterns)]
                 if bi * 16 + p not in existing and slot_tick(bi * 16 + p) < s.end]
        wanted.update(kept + empty[:count - len(kept)])
    notes = [n for n in selected if slot_of(n) in keep]
    source = selected or [Note(0, 9 if scope == "drums" else 0,
                              42 if scope == "drums" else 60, 0, s.ppq, 68)]
    for slot in sorted(wanted - keep):
        start = slot_tick(slot)
        window = next(((a, b, c) for a, b, c in (chord_windows or []) if a <= start < b), None)
        local = [n for n in source if slot // 16 == slot_of(n) // 16] or source
        parts = sorted({(n.track, n.channel) for n in local})
        for part in parts:
            part_notes = [n for n in local if (n.track, n.channel) == part]
            closest = min((n.start for n in part_notes), key=lambda tick: (abs(tick - start), tick))
            voicing = sorted((n for n in part_notes if n.start == closest), key=lambda n: n.pitch)
            # Alternatives vary pitch evidence as well as onset placement. The
            # full-voicing proposal avoids systematically reinforcing only roots.
            voices = voicing[:8] if variant == 3 else [voicing[(variant + slot // 4) % len(voicing)]]
            for note in voices:
                pitch = nearest(note.pitch, window[2].pcs) if window and note.channel != 9 else note.pitch
                end = min(s.end, window[1] if window else s.end, start + max(1, round(bar / 16 * .78)))
                notes.append(replace(note, pitch=pitch, start=start, end=max(start + 1, end)))
    # Removing onset groups must not silently remove an instrument's entire bar.
    for bi in range(bars):
        anchors = sorted(slot for slot in wanted if slot // 16 == bi)
        if not anchors:
            continue
        local = [n for n in source if slot_of(n) // 16 == bi]
        for part in sorted({(n.track, n.channel) for n in local}):
            if not any((n.track, n.channel) == part and slot_of(n) // 16 == bi for n in notes):
                note = next(n for n in local if (n.track, n.channel) == part)
                start = slot_tick(anchors[0])
                notes.append(replace(note, start=start, end=min(s.end, start + s.ppq)))
    # Preserve chord-tone evidence at retained onsets without inflating density.
    if chord_windows and scope != "drums":
        for start, end, chord in chord_windows:
            anchors = sorted(slot_tick(slot) for slot in wanted if start <= slot_tick(slot) < end)
            if not anchors:
                continue
            present = {n.pitch % 12 for n in notes if n.channel != 9 and n.start < end and n.end > start}
            reference = next((n for n in source if n.channel != 9 and n.start < end and n.end > start), None)
            if reference is not None:
                for pc in chord.pcs - present:
                    notes.append(replace(reference, pitch=nearest(reference.pitch, {pc}),
                                         start=anchors[0], end=min(end, anchors[0] + s.ppq)))
    parts = {(n.track, n.channel) for n in notes}
    baselines = {part: sum(n.velocity for n in source if (n.track, n.channel) == part) /
                 max(1, sum((n.track, n.channel) == part for n in source)) for part in parts}
    onsets = {part: sorted({n.start for n in notes if (n.track, n.channel) == part}) for part in parts}
    articulated = []
    for note in notes:
        part = note.track, note.channel
        following = next((tick for tick in onsets[part] if tick > note.start), s.end)
        interval = following - note.start
        gate = .78 if target_density >= .5 else .88
        end = min(note.end, note.start + max(1, round(interval * gate)))
        position = slot_of(note) % 16
        accent = 10 if position == 0 else 5 if position % 4 == 0 else 0 if position % 2 == 0 else -5
        velocity = max(1, min(127, round(baselines[part] + accent)))
        articulated.append(replace(note, end=max(note.start + 1, end), velocity=velocity))
    out.notes = [n for n in s.notes if not in_scope(n)] + articulated
    return canonical(out)


def edit_soft(s, target, attribute, strength=1., mode="all"):
    out = s.copy()
    rule = template(target, attribute)
    desired, current = rule["features"], symbolic_features(s)
    keys = set(desired)
    if mode == "expression":
        keys = {"register", "velocity", "gate"}
    elif mode == "rhythm":
        keys = {"density", "swing", "gate"}
    elif mode == "harmony":
        keys = {"minor", "tension", "polyphony"}
    elif mode == "velocity":
        keys = {"velocity"}
    if (mode == "rhythm" and rule["rhythm_patterns"] and bar_ticks(s) == 4 * s.ppq
            and any(n.channel == 9 for n in s.notes)):
        total, slots = rhythm_slots(s, scope="drums")
        density = len(slots) / total + strength * (desired["density"] - len(slots) / total)
        # This candidate is drum-only; pitched articulation has separate candidates.
        return apply_pattern(out, rule["rhythm_patterns"][0], density, 1)
    if "density" in keys:
        density = current["density"] + strength * (desired["density"] - current["density"])
        out = edit_rhythm(out, density)
    key = estimate_key(out) or (0, "major")
    if "minor" in keys:
        target_mode = "minor" if desired["minor"] >= .6 else "major" if desired["minor"] <= .4 else key[1]
        if strength >= .5:
            out = edit_key(out, (key[0], target_mode))
            key = (key[0], target_mode)
    scale = {(key[0] + v) % 12 for v in (MINOR if key[1] == "minor" else MAJOR)}
    shift = round((desired["register"] - current["register"]) * strength) if "register" in keys else 0
    velocity_delta = (desired["velocity"] - current["velocity"]) * strength if "velocity" in keys else 0
    gate_ratio = 1 + strength * (desired["gate"] / max(.1, current["gate"]) - 1) if "gate" in keys else 1
    tense_indices = set()
    if "tension" in keys:
        pitched_indices = [i for i, n in enumerate(out.notes) if n.channel != 9]
        fraction = current["tension"] + strength * (desired["tension"] - current["tension"])
        count = round(len(pitched_indices) * fraction)
        # Retain existing color notes first; new chromatic edits favor quiet notes.
        ordering = sorted(pitched_indices, key=lambda i: (
            out.notes[i].pitch % 12 in scale, out.notes[i].velocity,
            out.notes[i].end - out.notes[i].start, i))
        tense_indices = set(ordering[:count])
    notes = []
    for i, n in enumerate(out.notes):
        if n.channel == 9:
            notes.append(n)
            continue
        # Register moves by octaves so it does not accidentally transpose key.
        octave_shift = 12 * round(shift / 12)
        pitch = n.pitch + octave_shift
        while pitch < 0:
            pitch += 12
        while pitch > 127:
            pitch -= 12
        if "tension" in keys:
            pitch = nearest(pitch, set(range(12)) - scale if i in tense_indices else scale)
        start = n.start
        if "swing" in keys and .45 <= (n.start % out.ppq) / out.ppq <= .85:
            base = n.start - n.start % out.ppq
            swing = current["swing"] + strength * (desired["swing"] - current["swing"])
            start = round(base + out.ppq * (.5 + swing))
        start = min(out.end - 1, max(0, start))
        duration = max(1, round((n.end - n.start) * min(2., max(.4, gate_ratio))))
        changed = replace(n, pitch=pitch, velocity=max(1, min(127, round(n.velocity + velocity_delta))),
                          start=start, end=max(start + 1, min(out.end, start + duration)))
        notes.append(changed)
        if "polyphony" in keys and desired["polyphony"] > current["polyphony"] + .1 and i % 3 == 0:
            harmony = nearest(min(127, pitch + 4), scale, 1)
            notes.append(replace(changed, pitch=harmony, velocity=max(1, round(changed.velocity * .7))))
    out.notes = notes
    if "polyphony" in keys and desired["polyphony"] < current["polyphony"] - .1:
        # Thin simultaneous voices, but retain every distinct onset.
        groups = {}
        for n in out.notes:
            groups.setdefault((n.start, n.channel), []).append(n)
        out.notes = [n for group in groups.values() for n in sorted(group, key=lambda n: -n.velocity)[:2]]
    return canonical(out)


def repair_hard(s, targets):
    """Optional bounded bundle for stalled, coupled constraints, not a hidden final override."""
    out = s.copy()
    if "tempo" in targets.active:
        out = edit_tempo(out, targets.tempo)
    if "instrumentation" in targets.active:
        out = edit_instrumentation(out, targets.instrumentation)
    if "key" in targets.active:
        out = edit_key(out, targets.key)
    if "chord_progression" in targets.active:
        out = edit_chords(out, targets)
    if "rhythmic_intensity" in targets.active:
        out = (apply_pattern(out, targets.rhythm_pattern, targets.rhythmic_intensity)
               if targets.rhythm_pattern else edit_rhythm(out, targets.rhythmic_intensity, scope=targets.rhythm_scope,
                   chord_windows=targets.windows(out) if "chord_progression" in targets.active else None))
    return canonical(out)


def candidates(s, targets, attribute, limit=5, repair_bundle=False):
    if attribute == "tempo":
        proposals = [("set_bpm", edit_tempo(s, targets.tempo))]
    elif attribute == "key":
        proposals = [(f"transpose_scale_anchor_{v}", edit_key(s, targets.key, v)) for v in range(4)]
    elif attribute == "chord_progression":
        proposals = [(f"reharmonize_voicing_{v}", edit_chords(s, targets, v)) for v in range(5)]
    elif attribute == "rhythmic_intensity":
        proposals = [(f"density_pattern_{v}",
            apply_pattern(s, targets.rhythm_pattern, targets.rhythmic_intensity, v)
            if targets.rhythm_pattern else edit_rhythm(s, targets.rhythmic_intensity, v, targets.rhythm_scope,
                chord_windows=targets.windows(s) if "chord_progression" in targets.active else None))
            for v in range(4)]
    elif attribute == "instrumentation":
        proposals = [(f"gm_parts_{v}", edit_instrumentation(s, targets.instrumentation, v)) for v in range(2)]
    else:
        target = getattr(targets, attribute)
        specs = [(1., "all"), (1., "expression"), (1., "rhythm"), (1., "harmony"), (1., "velocity")]
        proposals = [(f"{attribute}_{mode}_{strength}", edit_soft(s, target, attribute, strength, mode))
                     for strength, mode in specs]
    if repair_bundle and attribute not in {"mood", "genre"}:
        proposals = proposals[:max(0, limit - 1)] + [("joint_hard_repair", repair_hard(s, targets))]
    seen, unique = {fingerprint(s)}, []
    for name, candidate in proposals:
        fp = fingerprint(candidate)
        if fp not in seen:
            seen.add(fp)
            unique.append((name, candidate))
    return unique[:limit]
