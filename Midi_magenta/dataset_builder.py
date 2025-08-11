#!/usr/bin/env python3

"""
dataset_builder.py

Utilities to build a MIDI dataset quickly:
- (Optional) Download MAESTRO via mirdata
- Copy MIDIs into a target folder
- Dedupe near-duplicates
- Segment pieces into bar windows for more data

CLI examples:
  # Just dedupe and segment your current MIDI_examples
  python3 Music/Midi_magenta/dataset_builder.py dedupe_segment \
      --input_dir /Users/olivia2/Desktop/Music/MIDI_examples \
      --segment_out /Users/olivia2/Desktop/Music/MIDI_examples/segmented \
      --bars 16 --hop 8

  # Download MAESTRO (large!), copy MIDIs, dedupe and segment
  python3 Music/Midi_magenta/dataset_builder.py maestro_full \
      --data_home /Users/olivia2/Desktop/maestro_data \
      --target /Users/olivia2/Desktop/Music/MIDI_examples \
      --segment_out /Users/olivia2/Desktop/Music/MIDI_examples/segmented \
      --bars 16 --hop 8
"""

from __future__ import annotations

import os
import sys
import shutil
import hashlib
from pathlib import Path
from typing import Optional

try:
    import mirdata  # type: ignore
except Exception:
    mirdata = None

try:
    from symusic.core import ScoreTick  # type: ignore
except Exception:
    ScoreTick = None

try:
    from miditoolkit import MidiFile  # type: ignore
except Exception:
    MidiFile = None


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def download_maestro(data_home: str) -> None:
    if mirdata is None:
        print("mirdata not installed. Run: pip install mirdata")
        sys.exit(1)
    print("\n⚠️  MAESTRO is large (~50GB). Ensure you have space and bandwidth.\n")
    d = mirdata.initialize('maestro', version='3.0.0', data_home=data_home)
    d.download()
    d.validate()
    print("✅ MAESTRO download/validate complete.")


def copy_maestro_midis(data_home: str, target_dir: str) -> int:
    if mirdata is None:
        print("mirdata not installed.")
        return 0
    d = mirdata.initialize('maestro', version='3.0.0', data_home=data_home)
    tracks = d.load_tracks()
    ensure_dir(target_dir)
    copied = 0
    for tr in tracks.values():
        p = getattr(tr, 'midi_path', None)
        if p and os.path.exists(p):
            dst = os.path.join(target_dir, os.path.basename(p))
            try:
                shutil.copy(p, dst)
                copied += 1
            except Exception:
                pass
    print(f"📦 Copied {copied} MAESTRO MIDIs to {target_dir}")
    return copied


def dedupe_midis(input_dir: str) -> int:
    if MidiFile is None:
        print("miditoolkit not installed.")
        return 0
    files = [f for f in os.listdir(input_dir) if f.lower().endswith((".mid", ".midi"))]
    seen = set()
    removed = 0
    for f in files:
        p = os.path.join(input_dir, f)
        try:
            m = MidiFile(p)
            events = []
            for inst in m.instruments:
                for n in inst.notes:
                    events.append((round(n.start/60), n.pitch, round((n.end-n.start)/60)))
            key = hashlib.sha1(repr(sorted(events)).encode()).hexdigest()
            if key in seen:
                os.remove(p)
                removed += 1
            else:
                seen.add(key)
        except Exception:
            continue
    print(f"🧹 Dedupe removed {removed} files from {input_dir}")
    return removed


def segment_midis(input_dir: str, output_dir: str, bars_per_window: int = 16, hop_bars: int = 8) -> int:
    if ScoreTick is None:
        print("symusic not installed. Run: pip install symusic (already included via miditok).")
        return 0
    ensure_dir(output_dir)
    count = 0
    for f in os.listdir(input_dir):
        if not f.lower().endswith((".mid", ".midi")):
            continue
        p = os.path.join(input_dir, f)
        try:
            with open(p, 'rb') as fh:
                data = fh.read()
            s = ScoreTick.from_midi(data, False)
            bars = getattr(s, 'bars', [])
            if not bars or len(bars) < 2:
                continue
            bar_starts = [b.start for b in bars]
            for i in range(0, max(1, len(bar_starts)-bars_per_window+1), hop_bars):
                start = bar_starts[i]
                j = min(i + bars_per_window, len(bar_starts)-1)
                end = bar_starts[j]
                seg = s.copy()
                seg.trim(start, end)
                out_name = f"{os.path.splitext(f)[0]}_bars{i}-{i+bars_per_window}.mid"
                out_path = os.path.join(output_dir, out_name)
                seg.dump_midi(out_path)
                count += 1
        except Exception:
            continue
    print(f"✂️  Segmented {count} windows to {output_dir}")
    return count


def main():
    import argparse
    ap = argparse.ArgumentParser(description="MIDI dataset builder")
    sub = ap.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('dedupe_segment', help='Dedupe and segment existing folder')
    p1.add_argument('--input_dir', required=True)
    p1.add_argument('--segment_out', required=True)
    p1.add_argument('--bars', type=int, default=16)
    p1.add_argument('--hop', type=int, default=8)

    p2 = sub.add_parser('maestro_full', help='Download MAESTRO, copy, dedupe, segment')
    p2.add_argument('--data_home', required=True)
    p2.add_argument('--target', required=True)
    p2.add_argument('--segment_out', required=True)
    p2.add_argument('--bars', type=int, default=16)
    p2.add_argument('--hop', type=int, default=8)

    args = ap.parse_args()

    if args.cmd == 'dedupe_segment':
        dedupe_midis(args.input_dir)
        segment_midis(args.input_dir, args.segment_out, args.bars, args.hop)
    elif args.cmd == 'maestro_full':
        download_maestro(args.data_home)
        copy_maestro_midis(args.data_home, args.target)
        dedupe_midis(args.target)
        segment_midis(args.target, args.segment_out, args.bars, args.hop)


if __name__ == '__main__':
    main()


