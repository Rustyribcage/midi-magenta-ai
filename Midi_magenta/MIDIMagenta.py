#!/usr/bin/env python3

"""
Example end-to-end script using Magenta + TensorFlow to:
1) Convert your MIDI files into a TFRecord of NoteSequences.
2) Train a Polyphony RNN model on that dataset.
3) Generate a new MIDI file from the trained model.
4) Convert that MIDI file to MusicXML via music21.

DISCLAIMER:
- This script is for demonstration purposes. You may need to adapt it for
  your particular environment, TensorFlow/Magenta version, or dataset.
"""

import os
import glob
import argparse

# -----------------------------
# Install instructions (if needed):
#   pip install magenta note-seq music21
# For TF 2.x, you also need tf.compat.v1 or install an older TF 1.x version.
# -----------------------------

import note_seq
from note_seq.protobuf import music_pb2
from note_seq import note_sequence_io
from note_seq.protobuf import generator_pb2

import music21

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()  # Needed if you're on TF 2.x and want TF 1.x style

# Magenta imports for the Polyphony RNN model
from magenta.models.polyphony_rnn import polyphony_model


def convert_midi_to_tfrecord(midi_dir, output_tfrecord):
    """
    Convert all .mid files in midi_dir into a single TFRecord of NoteSequences.
    """
    print(f"[*] Converting MIDI in '{midi_dir}' -> TFRecord: {output_tfrecord}")
    all_midis = glob.glob(os.path.join(midi_dir, '*.mid'))
    if not all_midis:
        print(f"[!] No MIDI files found in {midi_dir}. Exiting.")
        return

    with note_sequence_io.RecordWriter(output_tfrecord) as writer:
        for midi_file in all_midis:
            try:
                ns = note_seq.midi_file_to_note_sequence(midi_file)
                writer.write(ns)
                print(f"[+] Converted: {midi_file}")
            except Exception as e:
                print(f"[-] Skipped {midi_file} due to error: {e}")


def train_model(tfrecord_path, logdir, steps=2000):
    """
    Train a PolyphonyRNN model on the provided TFRecord of NoteSequences.
    Returns the trained TensorFlow Estimator for further use in generation.
    """
    print(f"[*] Training model on TFRecord: {tfrecord_path}")
    print(f"    Logdir: {logdir}, Steps: {steps}")

    # Build default config
    config = polyphony_model.default_configs['polyphony']
    model = polyphony_model.PolyphonyRnnModel(config)

    run_config = tf.estimator.RunConfig(log_step_count_steps=100)

    # Create the estimator
    estimator = model.create_estimator(
        run_config=run_config,
        hparams=config.hparams,
        master=''
    )

    def _parse_note_sequence(serialized_ns):
        """
        Parse NoteSequence from a serialized tf.Example string.
        We wrap in tf.py_function to read protos in a TF 1.x environment.
        """
        ns = music_pb2.NoteSequence.FromString(serialized_ns.numpy())
        return ns

    def input_fn():
        """
        Minimal input function that reads the TFRecord,
        converts each record to a NoteSequence (via py_function).
        
        Real usage typically uses a more sophisticated data pipeline (with
        Magenta’s official dataset creation, slicing, quantizing, etc.).
        """
        dataset = tf.data.TFRecordDataset([tfrecord_path])
        # Map each record to a NoteSequence object
        dataset = dataset.map(
            lambda x: tf.py_function(_parse_note_sequence, [x], [tf.string]),
            num_parallel_calls=tf.data.experimental.AUTOTUNE
        )
        # NOTE: The model's internal code expects features/labels differently.
        # This minimal example doesn't do the official Magenta data pipeline.
        # For demonstration, we'll just repeat the data indefinitely.
        dataset = dataset.repeat()
        dataset = dataset.batch(1)  # batch size of 1 for simplicity
        return dataset

    # Train the model
    estimator.train(input_fn=input_fn, steps=steps)
    print("[*] Training finished.")
    return estimator, model


def generate_midi(estimator, model, primer_midi, output_midi, total_seconds=8.0):
    """
    Generate a new MIDI from a trained RNN model, given a primer MIDI.
    Saves the result to output_midi.
    """
    print(f"[*] Generating new MIDI from primer '{primer_midi}' -> '{output_midi}'")
    primer_ns = note_seq.midi_file_to_note_sequence(primer_midi)

    generator_options = generator_pb2.GeneratorOptions()
    # We generate a short sequence after the primer (8 seconds by default)
    generator_options.generate_sections.add(
        start_time=primer_ns.total_time,
        end_time=primer_ns.total_time + total_seconds
    )

    # The model's generate() function needs a "temperature" or other parameters;
    # you can pass them in if you want more creativity.
    # For now, we'll use the defaults.

    generated_ns = model.generate(primer_ns, generator_options, estimator=estimator)

    # Convert NoteSequence to MIDI
    note_seq.sequence_proto_to_midi_file(generated_ns, output_midi)
    print("[*] Done generating. MIDI saved at:", output_midi)


def midi_to_musicxml(midi_path, xml_out):
    """
    Convert a MIDI file to MusicXML using music21.
    """
    print(f"[*] Converting MIDI -> MusicXML:\n    {midi_path} -> {xml_out}")
    try:
        score = music21.converter.parse(midi_path)
        score.write('musicxml', fp=xml_out)
        print("[*] MusicXML saved to:", xml_out)
    except Exception as e:
        print(f"[!] Error converting to MusicXML: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end Magenta (PolyphonyRNN) example to train on MIDI and generate new music in MIDI + MusicXML."
    )
    parser.add_argument(
        '--midi_dir', type=str, required=True,
        help="Folder containing your input .mid files for training."
    )
    parser.add_argument(
        '--primer_midi', type=str, required=True,
        help="A short primer MIDI file to seed the generation."
    )
    parser.add_argument(
        '--logdir', type=str, default='polyphony_rnn_logdir',
        help="Directory to store training logs/checkpoints."
    )
    parser.add_argument(
        '--tfrecord_out', type=str, default='training_dataset.tfrecord',
        help="Output TFRecord file containing NoteSequences."
    )
    parser.add_argument(
        '--generated_midi', type=str, default='generated_output.mid',
        help="Where to save the generated MIDI."
    )
    parser.add_argument(
        '--generated_xml', type=str, default='generated_output.musicxml',
        help="Where to save the converted MusicXML."
    )
    parser.add_argument(
        '--train_steps', type=int, default=200,
        help="Number of training steps (iteration) to run."
    )
    parser.add_argument(
        '--gen_seconds', type=float, default=8.0,
        help="How many seconds to generate beyond the primer."
    )

    args = parser.parse_args()

    # 1) Convert MIDI -> TFRecord
    convert_midi_to_tfrecord(args.midi_dir, args.tfrecord_out)

    # 2) Train model
    estimator, model = train_model(
        tfrecord_path=args.tfrecord_out,
        logdir=args.logdir,
        steps=args.train_steps
    )

    # 3) Generate new MIDI
    generate_midi(
        estimator=estimator,
        model=model,
        primer_midi=args.primer_midi,
        output_midi=args.generated_midi,
        total_seconds=args.gen_seconds
    )

    # 4) Convert to MusicXML
    midi_to_musicxml(args.generated_midi, args.generated_xml)
    print("[*] All done. Check your generated files!")


if __name__ == "__main__":
    main()
