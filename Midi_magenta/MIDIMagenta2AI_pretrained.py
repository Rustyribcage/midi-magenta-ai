#!/usr/bin/env python3

"""
Pretrained Magenta runner that:
- Uses MIDI in a given directory (default: ~/Desktop/Music/MIDI_examples)
- Analyzes style with existing utilities
- Generates new music with a pre-trained Melody RNN bundle (no local training)
- Applies human-like post-processing from the main module
"""

import os
import glob
import argparse
import numpy as np

import note_seq
from note_seq.protobuf import generator_pb2

# TensorFlow v1 compat (used by Magenta)
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# Magenta pretrained generator utilities
from magenta.models.melody_rnn import melody_rnn_sequence_generator
from magenta.models.performance_rnn import performance_sequence_generator
from magenta.models.shared import sequence_generator_bundle

# Reuse style analysis and humanizing utils from the main script
from MIDIMagenta2AI import (
    StyleAnalyzer,
    StyleAnalysis,
    HumanPlayingConstraints,
    NoteDurationFilter,
    _post_process_for_human_like_qualities,
    validate_generated_music,
)


def _apply_style_params_to_generator_options(generator_options: generator_pb2.GeneratorOptions,
                                             style: StyleAnalysis):
    """Map style analysis signals to generation arguments."""
    # Temperature nudged by articulation
    if style.articulation_style == "staccato":
        generator_options.args['temperature'].float_value = 1.2
    elif style.articulation_style == "legato":
        generator_options.args['temperature'].float_value = 0.8
    else:
        generator_options.args['temperature'].float_value = 1.0

    # Top-k based on density heuristic
    if style.note_density > 5.0:
        generator_options.args['top_k'].int_value = 60
    else:
        generator_options.args['top_k'].int_value = 30


def _score_sequence(ns: note_seq.NoteSequence, style: StyleAnalysis) -> float:
    """Heuristic scoring to pick the most human-like and style-consistent sample."""
    if ns.total_time <= 0 or len(ns.notes) == 0:
        return -1e9
    score = 0.0
    # Density closeness
    density = len(ns.notes) / max(1e-6, ns.total_time)
    score += max(0.0, 10.0 - abs(density - style.note_density))
    # Mean note length sanity
    lengths = [n.end_time - n.start_time for n in ns.notes]
    if lengths:
        m = float(np.mean(lengths))
        if 0.08 < m < 2.5:
            score += 3.0
    # Pitch variety
    pitches = [n.pitch for n in ns.notes]
    if pitches:
        rng = max(pitches) - min(pitches)
        score += min(24.0, rng) / 6.0  # up to +4
    # Velocity variety
    velocities = [n.velocity for n in ns.notes]
    if velocities:
        vstd = float(np.std(velocities))
        if 8.0 < vstd < 45.0:
            score += 3.0
    return score


def _pick_primer(midi_dir: str) -> str:
    """Pick the first MIDI in the directory as a default primer."""
    candidates = sorted(glob.glob(os.path.join(midi_dir, '*.mid')))
    if not candidates:
        raise FileNotFoundError(f"No MIDI files found in {midi_dir}")
    return candidates[0]


def _load_pretrained_generator(model_family: str, bundle_path: str, generator_name: str):
    """Load a pre-trained generator (melody_rnn or performance_rnn) from a bundle."""
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")
    bundle = sequence_generator_bundle.read_bundle_file(bundle_path)
    if model_family == 'melody_rnn':
        generator_map = melody_rnn_sequence_generator.get_generator_map()
    elif model_family == 'performance_rnn':
        generator_map = performance_sequence_generator.get_generator_map()
    else:
        raise ValueError("model_family must be 'melody_rnn' or 'performance_rnn'")

    if generator_name not in generator_map:
        raise ValueError(f"Unknown generator '{generator_name}'. Available: {list(generator_map.keys())}")
    generator = generator_map[generator_name](checkpoint=None, bundle=bundle)
    generator.initialize()
    return generator


def generate_with_pretrained(primer_midi: str,
                             output_midi: str,
                             bundle_path: str,
                             style: StyleAnalysis,
                             total_seconds: float = 30.0,
                             model_family: str = 'performance_rnn',
                             generator_name: str = 'performance_with_dynamics',
                             num_samples: int = 4) -> str:
    """Generate music using a pre-trained Melody RNN and apply human-like post-processing."""
    print(f"[*] Primer: {primer_midi}")
    print(f"[*] Using bundle: {bundle_path}")
    print(f"[*] Model: {model_family}:{generator_name}")

    generator = _load_pretrained_generator(model_family, bundle_path, generator_name)

    primer_ns = note_seq.midi_file_to_note_sequence(primer_midi)

    # Try multiple temperature settings to encourage diverse yet controlled outputs
    temps = [0.9, 1.0, 1.1, 1.2]
    temps = temps[:max(1, num_samples)]

    best_ns = None
    best_score = -1e9

    for t in temps:
        generator_options = generator_pb2.GeneratorOptions()
        generator_options.generate_sections.add(
            start_time=primer_ns.total_time,
            end_time=primer_ns.total_time + total_seconds,
        )
        _apply_style_params_to_generator_options(generator_options, style)
        generator_options.args['temperature'].float_value = float(t)

        cand_ns = generator.generate(primer_ns, generator_options)

        # Apply human-like filters and post-processing
        constraints = HumanPlayingConstraints()
        if style.articulation_style == "staccato":
            constraints.min_note_duration = 0.03125
            constraints.max_notes_per_second = 12.0
        elif style.articulation_style == "legato":
            constraints.min_note_duration = 0.125
            constraints.max_notes_per_second = 6.0

        duration_filter = NoteDurationFilter(constraints)
        cand_ns = duration_filter.filter_note_sequence(cand_ns)
        cand_ns = _post_process_for_human_like_qualities(cand_ns, style)

        score = _score_sequence(cand_ns, style)
        if score > best_score:
            best_score = score
            best_ns = cand_ns

    if best_ns is None:
        best_ns = primer_ns

    note_seq.sequence_proto_to_midi_file(best_ns, output_midi)
    print(f"[*] Saved: {output_midi} (score={best_score:.2f})")

    ok, msg = validate_generated_music(output_midi)
    print(("[+] " if ok else "[-] ") + msg)
    return output_midi


def main():
    default_midi_dir = os.path.expanduser('~/Desktop/Music/MIDI_examples')
    default_out = os.path.join(default_midi_dir, 'generated_human_like.mid')

    parser = argparse.ArgumentParser(description="Pretrained Magenta generation with human-like post-processing")
    parser.add_argument('--midi_dir', type=str, default=default_midi_dir,
                        help='Directory of MIDI examples (training/style source)')
    parser.add_argument('--primer_midi', type=str, default=None,
                        help='Primer MIDI path (defaults to first file in midi_dir)')
    parser.add_argument('--bundle_path', type=str, required=True,
                        help='Path to a Magenta Melody RNN bundle (e.g., attention_rnn.mag)')
    parser.add_argument('--output_midi', type=str, default=default_out,
                        help='Where to save the generated MIDI')
    parser.add_argument('--gen_seconds', type=float, default=30.0,
                        help='Seconds to generate beyond primer')
    parser.add_argument('--model_family', type=str, default='performance_rnn', choices=['melody_rnn','performance_rnn'],
                        help='Generator family to use')
    parser.add_argument('--generator_name', type=str, default='performance_with_dynamics',
                        help='Specific generator key (e.g., performance_with_dynamics, attention_rnn)')
    parser.add_argument('--num_samples', type=int, default=4, help='Try N samples and keep best')

    args = parser.parse_args()

    midi_dir = args.midi_dir
    primer = args.primer_midi or _pick_primer(midi_dir)

    # Style analysis from the provided directory
    analyzer = StyleAnalyzer()
    midi_files = sorted(glob.glob(os.path.join(midi_dir, '*.mid')))
    style = analyzer.analyze_composer_style(midi_files)

    print("[*] Style analysis summary:")
    print(f"    - Avg tempo: {style.avg_tempo:.1f} BPM")
    print(f"    - Key: {style.key_signature}")
    print(f"    - Density: {style.note_density:.2f} notes/sec")
    print(f"    - Articulation: {style.articulation_style}")

    # Generate
    out_path = generate_with_pretrained(
        primer_midi=primer,
        output_midi=args.output_midi,
        bundle_path=args.bundle_path,
        style=style,
        total_seconds=args.gen_seconds,
        model_family=args.model_family,
        generator_name=args.generator_name,
        num_samples=args.num_samples,
    )

    # Optional: also write MusicXML next to MIDI
    try:
        xml_out = out_path.replace('.mid', '.xml')
        # Use note_seq conversion pipelines or music21 (available in main module).
        # Import locally to avoid heavy import-time costs if not needed.
        import music21
        score = music21.converter.parse(out_path)
        score.write('musicxml', fp=xml_out)
        print(f"[*] MusicXML written: {xml_out}")
    except Exception as e:
        print(f"[!] MusicXML export skipped: {e}")


if __name__ == '__main__':
    main()


