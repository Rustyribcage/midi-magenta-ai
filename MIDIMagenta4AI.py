#!/usr/bin/env python3

"""
Lightweight Magenta runner (Windows-friendly) using a pretrained bundle.

- Reuses style analysis + humanization from Midi_magenta/MIDIMagenta2AI_pretrained.py
- Supports auto-downloading a known Magenta bundle on first run
- Does NOT change your system Python; use in a separate venv

Example (PowerShell):
  # 1) Create/activate an isolated venv (recommended)
  #    python -m venv Music_python\\magenta_venv
  #    .\\Music_python\\magenta_venv\\Scripts\\Activate.ps1
  #    python -m pip install --upgrade pip
  #    pip install magenta==2.1.0 note-seq==0.0.5 pretty_midi mido music21 tensorflow-cpu==2.12.1

  # 2) Run with auto-download of a pretrained bundle
  #    python Music_python\\MIDIMagenta4AI.py \
  #      --midi_dir Music_python\\MIDI_examples \
  #      --auto_download_bundle \
  #      --gen_seconds 20

This script keeps to pretrained generation to avoid heavy local training.
"""

import os
import sys
import glob
import argparse
from typing import Optional


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MIDI_MAGENTA_DIR = os.path.join(THIS_DIR, 'Midi_magenta')
if MIDI_MAGENTA_DIR not in sys.path:
    sys.path.insert(0, MIDI_MAGENTA_DIR)


def _safe_import_pretrained_utils():
    try:
        from MIDIMagenta2AI_pretrained import (
            StyleAnalyzer,
            generate_with_pretrained,
        )
        return StyleAnalyzer, generate_with_pretrained, None
    except Exception as e:
        return None, None, e


def _default_paths():
    default_midi_dir = os.path.join(THIS_DIR, 'MIDI_examples')
    default_output = os.path.join(default_midi_dir, 'generated_magenta.mid')
    bundles_dir = os.path.join(MIDI_MAGENTA_DIR, 'bundles')
    return default_midi_dir, default_output, bundles_dir


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _download_file(url: str, dest_path: str):
    import urllib.request
    _ensure_dir(os.path.dirname(dest_path))
    print(f"[*] Downloading bundle:\n    {url}\n    -> {dest_path}")
    urllib.request.urlretrieve(url, dest_path)
    print("[+] Download complete.")


def _resolve_bundle(bundle_path: Optional[str], auto_download: bool, model_family: str, generator_name: str, bundles_dir: str) -> str:
    if bundle_path and os.path.exists(bundle_path):
        return bundle_path

    # Known public Magenta bundle URLs
    urls = {
        ('performance_rnn', 'performance_with_dynamics'): 'https://storage.googleapis.com/magentadata/models/performance_rnn/performance_with_dynamics.mag',
        ('melody_rnn', 'attention_rnn'): 'https://storage.googleapis.com/magentadata/models/melody_rnn/attention_rnn.mag',
    }

    key = (model_family, generator_name)
    if not auto_download:
        raise FileNotFoundError("Bundle path not provided or not found. Provide --bundle_path or pass --auto_download_bundle.")

    if key not in urls:
        raise ValueError(f"No known download URL for {model_family}:{generator_name}. Provide --bundle_path explicitly.")

    filename = os.path.basename(urls[key])
    dest = os.path.join(bundles_dir, filename)
    if not os.path.exists(dest):
        _download_file(urls[key], dest)
    return dest


def _pick_primer(midi_dir: str) -> str:
    candidates = sorted(glob.glob(os.path.join(midi_dir, '*.mid')))
    if not candidates:
        raise FileNotFoundError(f"No MIDI files found in {midi_dir}")
    return candidates[0]


def main():
    default_midi_dir, default_output, bundles_dir = _default_paths()

    parser = argparse.ArgumentParser(description="Magenta pretrained MIDI generation (minimal, Windows-friendly)")
    parser.add_argument('--midi_dir', type=str, default=default_midi_dir, help='Directory of MIDI examples (for style + primer selection)')
    parser.add_argument('--primer_midi', type=str, default=None, help='Optional explicit primer MIDI path (defaults to first .mid in midi_dir)')
    parser.add_argument('--output_midi', type=str, default=default_output, help='Where to save the generated MIDI')
    parser.add_argument('--gen_seconds', type=float, default=20.0, help='Seconds to generate beyond primer end')
    parser.add_argument('--model_family', type=str, default='performance_rnn', choices=['melody_rnn', 'performance_rnn'], help='Pretrained model family')
    parser.add_argument('--generator_name', type=str, default='performance_with_dynamics', help='Generator key (e.g., performance_with_dynamics, attention_rnn)')
    parser.add_argument('--num_samples', type=int, default=4, help='Try N samples and keep best')
    parser.add_argument('--bundle_path', type=str, default=None, help='Path to a .mag bundle; if omitted, can auto-download')
    parser.add_argument('--auto_download_bundle', action='store_true', help='Auto-download a known Magenta bundle if missing')

    args = parser.parse_args()

    StyleAnalyzer, generate_with_pretrained, import_err = _safe_import_pretrained_utils()
    if import_err is not None:
        print("[!] Missing dependencies for Magenta pretrained utilities.")
        print("    Create/activate a dedicated venv and install:")
        print("      pip install magenta==2.1.0 note-seq==0.0.5 pretty_midi mido music21 tensorflow-cpu==2.12.1")
        print(f"    Import error: {import_err}")
        raise SystemExit(1)

    _ensure_dir(os.path.dirname(args.output_midi))
    _ensure_dir(bundles_dir)

    primer = args.primer_midi or _pick_primer(args.midi_dir)

    # Quick style pass from midi_dir
    midi_files = sorted(glob.glob(os.path.join(args.midi_dir, '*.mid')))
    if not midi_files:
        raise FileNotFoundError(f"No MIDI files found in {args.midi_dir}")
    analyzer = StyleAnalyzer()
    style = analyzer.analyze_composer_style(midi_files)

    # Ensure bundle
    bundle = _resolve_bundle(args.bundle_path, args.auto_download_bundle, args.model_family, args.generator_name, bundles_dir)

    # Generate
    out_path = generate_with_pretrained(
        primer_midi=primer,
        output_midi=args.output_midi,
        bundle_path=bundle,
        style=style,
        total_seconds=float(args.gen_seconds),
        model_family=args.model_family,
        generator_name=args.generator_name,
        num_samples=int(args.num_samples),
    )

    print(f"[+] Done. Output: {out_path}")


if __name__ == '__main__':
    main()


