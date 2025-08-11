#!/usr/bin/env python3

"""
Arrange a piano MIDI to a guitar-friendly part and export MusicXML.

Steps:
- Constrain pitches to guitar range (E2=40 to E6=88 by default)
- Optionally transpose to target key
- Reduce dense chords to 3-4 note voicings
- Slightly separate overlapping notes to emulate plucked strings
- Export arranged MIDI and MusicXML
"""

import os
import argparse
import numpy as np
import pretty_midi


GUITAR_MIN = 40  # E2
GUITAR_MAX = 88  # E6


def clamp_guitar_range(pitch: int) -> int:
    return int(np.clip(pitch, GUITAR_MIN, GUITAR_MAX))


def thin_chord(notes, max_notes: int = 4):
    """Keep up to max_notes by prioritizing bass + upper partials."""
    if len(notes) <= max_notes:
        return notes
    # Sort by pitch; keep lowest and highest spread evenly
    sorted_notes = sorted(notes, key=lambda n: n.pitch)
    keep = [sorted_notes[0]]
    if max_notes > 1:
        keep.append(sorted_notes[-1])
    # Fill middle picks
    remaining = sorted_notes[1:-1]
    step = max(1, len(remaining) // max(1, (max_notes - 2)))
    idx = 0
    while len(keep) < max_notes and idx < len(remaining):
        keep.append(remaining[idx])
        idx += step
    keep = sorted(keep, key=lambda n: n.start)
    return keep[:max_notes]


def separate_plucks(notes, separation: float = 0.01):
    """Offset start times slightly to emulate arpeggiated pluck."""
    for i, n in enumerate(notes):
        n.start += i * separation
        n.end = max(n.end, n.start + 0.05)
    return notes


def arrange_piano_to_guitar(src_midi: str, out_midi: str, out_musicxml: str, transpose_semitones: int = 0):
    pm = pretty_midi.PrettyMIDI(src_midi)

    guitar = pretty_midi.Instrument(program=24, is_drum=False, name='Guitar (nylon)')  # Program 24

    # Collect simultaneous notes roughly per onset time bins
    all_notes = [n for inst in pm.instruments for n in inst.notes]
    if not all_notes:
        raise ValueError('No notes found in source MIDI')

    all_notes.sort(key=lambda n: n.start)
    bin_size = 0.06
    current_bin_start = None
    bin_notes = []

    def flush_bin():
        if not bin_notes:
            return
        # Clamp range, transpose, thin chords, and separate plucks
        for n in bin_notes:
            n.pitch = clamp_guitar_range(n.pitch + transpose_semitones)
        thinned = thin_chord(bin_notes, max_notes=4)
        plucked = separate_plucks(thinned, separation=0.01)
        for n in plucked:
            guitar.notes.append(n)

    for n in all_notes:
        if current_bin_start is None:
            current_bin_start = n.start
        if n.start - current_bin_start <= bin_size:
            bin_notes.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
        else:
            flush_bin()
            current_bin_start = n.start
            bin_notes = [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end)]

    flush_bin()

    out_pm = pretty_midi.PrettyMIDI()
    out_pm.instruments.append(guitar)
    out_pm.time_signature_changes = pm.time_signature_changes
    out_pm.key_signature_changes = pm.key_signature_changes
    out_pm.tempo_changes = pm.tempo_changes
    out_pm.resolution = pm.resolution
    out_pm.write(out_midi)
    print(f"[+] Wrote arranged guitar MIDI: {out_midi}")

    # MusicXML using music21
    try:
        import music21
        s = music21.converter.parse(out_midi)
        s.write('musicxml', fp=out_musicxml)
        print(f"[+] Wrote MusicXML: {out_musicxml}")
    except Exception as e:
        print(f"[!] MusicXML export skipped: {e}")


def main():
    parser = argparse.ArgumentParser(description='Arrange a piano MIDI into a guitar-friendly part')
    parser.add_argument('--src_midi', type=str, required=True, help='Input piano/generative MIDI')
    parser.add_argument('--out_midi', type=str, required=True, help='Output guitar MIDI')
    parser.add_argument('--out_xml', type=str, required=True, help='Output MusicXML path')
    parser.add_argument('--transpose', type=int, default=0, help='Transpose semitones for guitar range/key')
    args = parser.parse_args()

    arrange_piano_to_guitar(args.src_midi, args.out_midi, args.out_xml, transpose_semitones=args.transpose)


if __name__ == '__main__':
    main()


