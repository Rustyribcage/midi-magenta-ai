#!/usr/bin/env python3

"""
Fine-tune Magenta Performance RNN (with dynamics) on a local MIDI folder.

Pipeline (leverages Magenta CLIs installed via `pip install magenta`):
1) convert_dir_to_note_sequences -> notesequences.tfrecord
2) performance_rnn_create_dataset -> training/eval SequenceExamples
3) performance_rnn_train -> fine-tune from scratch or continue
4) convert_checkpoint_to_bundle -> .mag bundle for generation

Example:
  python finetune_performance_rnn.py \
    --input_dir /Users/olivia2/Desktop/Music/MIDI_examples_augmented \
    --work_dir /Users/olivia2/Desktop/Music/Midi_magenta/work_perf \
    --run_name chopin_ft \
    --num_training_steps 6000
"""

import os
import argparse
import subprocess


def run(cmd: str):
    print(f"[*] {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def main():
    parser = argparse.ArgumentParser(description='Fine-tune Performance RNN on a MIDI folder')
    parser.add_argument('--input_dir', type=str, required=True, help='Folder with (augmented) MIDI files')
    parser.add_argument('--work_dir', type=str, required=True, help='Working directory for outputs')
    parser.add_argument('--run_name', type=str, default='perf_ft', help='Name for this training run')
    parser.add_argument('--config', type=str, default='performance_with_dynamics', help='Performance RNN config')
    parser.add_argument('--eval_ratio', type=float, default=0.1, help='Eval split for dataset creation')
    parser.add_argument('--num_training_steps', type=int, default=6000, help='Training steps')
    parser.add_argument('--continue_training', action='store_true', help='Continue training if checkpoint exists')
    parser.add_argument('--bundle_out', type=str, default=None, help='Path to save resulting .mag bundle')
    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)

    ns_path = os.path.join(work_dir, f"{args.run_name}_notesequences.tfrecord")
    dataset_dir = os.path.join(work_dir, f"{args.run_name}_dataset")
    run_dir = os.path.join(work_dir, f"{args.run_name}_run")
    bundle_out = args.bundle_out or os.path.join(work_dir, f"{args.run_name}_{args.config}.mag")

    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)

    # 1) Convert MIDI dir -> NoteSequences
    if not os.path.exists(ns_path):
        run(
            f"convert_dir_to_note_sequences --input_dir='{args.input_dir}' "
            f"--output_file='{ns_path}' --recursive"
        )
    else:
        print(f"[=] Skipping NoteSequences (exists): {ns_path}")

    # 2) Create dataset for Performance RNN
    # Produces training_performances.tfrecord* and eval_performances.tfrecord*
    expected_training_glob = os.path.join(dataset_dir, 'training_performances.tfrecord*')
    if not any([p.endswith('.tfrecord') or p.endswith('.tfrecord-00000-of-00001') for p in os.listdir(dataset_dir) or []]):
        run(
            f"performance_rnn_create_dataset --config={args.config} "
            f"--input='{ns_path}' --output_dir='{dataset_dir}' --eval_ratio={args.eval_ratio}"
        )
    else:
        print(f"[=] Skipping dataset creation (files exist in): {dataset_dir}")

    # 3) Train
    # If continue_training is False and run_dir has checkpoints, user may want to clear it manually
    run(
        f"performance_rnn_train --config={args.config} --run_dir='{run_dir}' "
        f"--sequence_example_file='{expected_training_glob}' --num_training_steps={args.num_training_steps}"
        + (" --hparams=learning_rate=0.0005" )
    )

    # 4) Export checkpoint -> bundle
    # Pick the latest checkpoint in run_dir (model.ckpt-XXXX)
    # Magenta provides a CLI for this conversion
    latest_ckpt = os.path.join(run_dir, 'train')
    # Some versions store directly in run_dir; try both
    ckpt_arg = run_dir if os.path.exists(os.path.join(run_dir, 'checkpoint')) else latest_ckpt

    run(
        f"convert_checkpoint_to_bundle --checkpoint='{ckpt_arg}' --bundle_out='{bundle_out}' --generator_name={args.config}"
    )

    print(f"[+] Bundle written: {bundle_out}")


if __name__ == '__main__':
    main()


