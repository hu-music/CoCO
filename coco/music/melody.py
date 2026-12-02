"""Optional explicit note constraints, separate from the seven attribute targets."""
from dataclasses import replace
import math

import mido

from coco.music.midi import Note, canonical


def validate_melody(notes, beats):
    if not isinstance(notes, list) or len(notes) > 256:
        raise ValueError("melody must contain at most 256 explicitly requested notes")
    clean = []
    for note in notes:
        if not isinstance(note, dict) or set(note) != {"pitch", "onset_beats", "duration_beats"}:
            raise ValueError("Melody notes need pitch, onset_beats and duration_beats")
        pitch, onset, duration = note["pitch"], note["onset_beats"], note["duration_beats"]
        if isinstance(pitch, bool) or not isinstance(pitch, int) or not 0 <= pitch <= 127:
            raise ValueError("Melody pitch must be a MIDI integer in 0..127")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (onset, duration)) or not (0 <= onset < beats and 0 < duration <= beats-onset):
            raise ValueError("Melody note timing exceeds the requested section structure")
        clean.append(dict(pitch=pitch,onset_beats=onset,duration_beats=duration))
    clean.sort(key=lambda n:(n["onset_beats"],n["pitch"]))
    for i, note in enumerate(clean):
        if any(other["pitch"]==note["pitch"] and
               other["onset_beats"] < note["onset_beats"]+note["duration_beats"]
               for other in clean[i+1:]):
            raise ValueError("Overlapping requested notes with the same pitch are ambiguous")
    return clean


class FixedMelody:
    """Search edits accompaniment; every evaluated candidate retains exact notes."""
    def __init__(self, seed, notes, program, offset_beats=0):
        self.track = len(seed.events)
        used = {n.channel for n in seed.notes}
        available = [ch for ch in range(15,-1,-1) if ch != 9 and ch not in used]
        if not available:
            raise ValueError("Explicit melody needs one free MIDI channel")
        self.channel, self.program = available[0], program
        self.notes = []
        section_beats = seed.end / seed.ppq
        for note in notes:
            start = max(0,note["onset_beats"]-offset_beats)
            end = min(section_beats,note["onset_beats"]+note["duration_beats"]-offset_beats)
            if end > start:
                self.notes.append(Note(self.track,self.channel,note["pitch"],round(start*seed.ppq),round(end*seed.ppq),80))

    def editable(self, state):
        out=state.copy()
        out.notes=[n for n in out.notes if n.track != self.track]
        out.events=out.events[:self.track]
        return out

    def __call__(self, state):
        out=self.editable(state)
        while len(out.events)<=self.track:
            out.events.append([])
        out.events[self.track]=[(0,mido.MetaMessage("track_name",name="Explicit user melody")),
                                (0,mido.Message("program_change",channel=self.channel,program=self.program))]
        out.notes += self.notes
        return canonical(out)


def verify_melody(state, notes):
    tracks={index for index,events in enumerate(state.events)
            if any(m.type=="track_name" and m.name=="Explicit user melody" for _,m in events)}
    actual=[n for n in state.notes if n.track in tracks]
    missing=[]
    for note in notes:
        start=round(note["onset_beats"]*state.ppq)
        end=round((note["onset_beats"]+note["duration_beats"])*state.ppq)
        # A note spanning sections is represented by contiguous split notes.
        cursor=start
        for n in sorted((n for n in actual if n.pitch==note["pitch"]),key=lambda n:n.start):
            if n.start <= cursor < n.end:
                cursor=n.end
        if cursor < end:
            missing.append(note)
    return {"requested_notes":len(notes),"verified":not missing,"missing":missing}
