#!/usr/bin/env python3

"""
Dataset augmentation for MIDI collections (e.g., Chopin examples):
- Transpositions in a small semitone window
- Velocity jitter and slight timing humanization
- Minimum duration enforcement to avoid micro-notes

Outputs augmented .mid files into an output directory.
"""

import os
import glob
import argparse
from typing import List

import numpy as np
import pretty_midi


def list_midis(input_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(input_dir, '*.mid')))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def transpose_pm(pm: pretty_midi.PrettyMIDI, semitones: int) -> pretty_midi.PrettyMIDI:
    new_pm = pretty_midi.PrettyMIDI()
    for inst in pm.instruments:
        new_inst = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        for n in inst.notes:
            nn = pretty_midi.Note(
                velocity=n.velocity,
                pitch=int(np.clip(n.pitch + semitones, 0, 127)),
                start=n.start,
                end=n.end,
            )
            new_inst.notes.append(nn)
        new_pm.instruments.append(new_inst)
    new_pm.time_signature_changes = pm.time_signature_changes
    new_pm.key_signature_changes = pm.key_signature_changes
    new_pm.tempo_changes = pm.tempo_changes
    new_pm.resolution = pm.resolution
    return new_pm


def jitter_pm(pm: pretty_midi.PrettyMIDI, velocity_std: int = 6, time_std: float = 0.01,
              min_duration: float = 0.03) -> pretty_midi.PrettyMIDI:
    for inst in pm.instruments:
        for n in inst.notes:
            # Velocity jitter
            n.velocity = int(np.clip(n.velocity + np.random.normal(0, velocity_std), 1, 127))
            # Timing jitter
            jitter = float(np.random.normal(0, time_std))
            n.start = max(0.0, n.start + jitter)
            n.end = max(n.start + min_duration, n.end + jitter)
    return pm


def augment_file(src_path: str, out_dir: str, transpositions: List[int]):
    base = os.path.splitext(os.path.basename(src_path))[0]
    try:
        pm = pretty_midi.PrettyMIDI(src_path)
    except Exception as e:
        print(f"[!] Skip {src_path}: {e}")
        return

    for t in transpositions:
        try:
            pm_t = transpose_pm(pm, t) if t != 0 else pretty_midi.PrettyMIDI(src_path)
            pm_j = jitter_pm(pm_t)
            out_path = os.path.join(out_dir, f"{base}_t{t:+d}.mid")
            pm_j.write(out_path)
            print(f"[+] Wrote {out_path}")
        except Exception as e:
            print(f"[-] Failed {base} t{t:+d}: {e}")


def main():
    default_in = os.path.expanduser('~/Desktop/Music/MIDI_examples')
    default_out = os.path.expanduser('~/Desktop/Music/MIDI_examples_augmented')

    parser = argparse.ArgumentParser(description='Augment a MIDI dataset with transposition and humanization')
    parser.add_argument('--input_dir', type=str, default=default_in, help='Folder with original MIDIs')
    parser.add_argument('--output_dir', type=str, default=default_out, help='Where to write augmented MIDIs')
    parser.add_argument('--transpose_min', type=int, default=-2, help='Minimum semitone shift')
    parser.add_argument('--transpose_max', type=int, default=+2, help='Maximum semitone shift')
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    files = list_midis(args.input_dir)
    if not files:
        raise FileNotFoundError(f"No MIDI files in {args.input_dir}")

    ts = list(range(args.transpose_min, args.transpose_max + 1))
    for f in files:
        augment_file(f, args.output_dir, ts)

    print(f"[*] Augmentation complete. Output: {args.output_dir}")


if __name__ == '__main__':
    main()


