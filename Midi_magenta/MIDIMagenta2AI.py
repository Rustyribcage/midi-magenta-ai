#!/usr/bin/env python3

"""
Enhanced Magenta + TensorFlow script for human-like music generation:
1) Advanced MIDI preprocessing with style analysis
2) Multiple model architectures (Music Transformer, Melody RNN, etc.)
3) Sophisticated generation controls for realistic music
4) Style transfer and composer-specific training
5) Quality validation and human-like pattern detection

DISCLAIMER:
- This script is for demonstration purposes. You may need to adapt it for
  your particular environment, TensorFlow/Magenta version, or dataset.
"""

# ---------------------------------------------
# TODO (Future, not for today): Dockerized Magenta setup
# Rationale: Run Magenta in an isolated container (Python 3.8 inside Docker)
# without touching the host's Python or existing environments.
#
# 1) Create Dockerfile (placed in Music/Midi_magenta/):
#    ----------------------------------------------
#    FROM python:3.8-slim
#    RUN pip install --no-cache-dir magenta==2.1.0 note-seq==0.0.4 pretty_midi music21 mido
#    WORKDIR /workspace
#    ----------------------------------------------
#
# 2) Build the image:
#    docker build -t magenta38 /Users/olivia2/Desktop/Music/Midi_magenta
#
# 3) Augment dataset (containerized):
#    docker run --rm -v /Users/olivia2/Desktop:/workspace magenta38 \
#      python /workspace/Music/Midi_magenta/dataset_augment.py \
#      --input_dir /workspace/Music/MIDI_examples \
#      --output_dir /workspace/Music/MIDI_examples_augmented \
#      --transpose_min -2 --transpose_max 2
#
# 4) Generate with pre-trained Performance RNN (containerized):
#    docker run --rm -v /Users/olivia2/Desktop:/workspace magenta38 \
#      python /workspace/Music/Midi_magenta/MIDIMagenta2AI_pretrained.py \
#      --bundle_path /workspace/Music/Midi_magenta/performance_with_dynamics.mag \
#      --model_family performance_rnn \
#      --generator_name performance_with_dynamics \
#      --midi_dir /workspace/Music/MIDI_examples_augmented \
#      --gen_seconds 90 \
#      --num_samples 8
#
# 5) Optional fine-tune (containerized):
#    docker run --rm -v /Users/olivia2/Desktop:/workspace magenta38 \
#      python /workspace/Music/Midi_magenta/finetune_performance_rnn.py \
#      --input_dir /workspace/Music/MIDI_examples_augmented \
#      --work_dir /workspace/Music/Midi_magenta/work_perf \
#      --run_name chopin_ft \
#      --num_training_steps 6000
#
# Notes:
# - The container sees your Desktop under /workspace via the bind mount (-v ...:/workspace).
# - No changes are made to the host Python. Everything Magenta-related is inside the container.
# ---------------------------------------------

import os
import glob
import argparse
import numpy as np
from typing import List, Dict, Tuple, Optional

# -----------------------------
# Install instructions (if needed):
#   pip install magenta note-seq music21 pretty_midi mido
#   pip install tensorflow==2.8.0  # For better compatibility
# -----------------------------

import note_seq
from note_seq.protobuf import music_pb2
from note_seq import note_sequence_io
from note_seq.protobuf import generator_pb2
from note_seq import constants
from note_seq import sequences_lib
from note_seq import midi_io

import music21
import pretty_midi
import mido

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# Enhanced Magenta imports
from magenta.models.music_vae import configs
from magenta.models.music_vae.trained_model import TrainedModel
from magenta.models.melody_rnn import melody_rnn_sequence_generator
from magenta.models.music_transformer import music_transformer_sequence_generator
from magenta.models.polyphony_rnn import polyphony_rnn_sequence_generator

import logging
from tqdm import tqdm
import yaml
from dataclasses import dataclass
import json
from collections import defaultdict

@dataclass
class StyleAnalysis:
    """Analysis of composer's musical style"""
    avg_tempo: float
    key_signature: str
    time_signature: str
    note_density: float
    chord_progression_patterns: List[str]
    rhythmic_patterns: List[str]
    dynamic_range: Tuple[float, float]
    phrase_lengths: List[int]
    articulation_style: str

@dataclass
class TrainingConfig:
    """Enhanced configuration for training parameters"""
    batch_size: int = 32
    learning_rate: float = 0.001
    dropout_rate: float = 0.5
    temperature: float = 1.0
    max_sequence_length: int = 512
    
    # Enhanced parameters
    model_type: str = "music_transformer"  # music_transformer, melody_rnn, music_vae
    style_weight: float = 0.3
    coherence_weight: float = 0.7
    phrase_aware: bool = True
    chord_aware: bool = True
    rhythm_aware: bool = True

class StyleAnalyzer:
    """Analyzes MIDI files to extract composer-specific style patterns"""
    
    def __init__(self):
        self.style_patterns = defaultdict(list)
        self.composer_signatures = {}
    
    def analyze_composer_style(self, midi_files: List[str]) -> StyleAnalysis:
        """Analyze a collection of MIDI files to extract style patterns"""
        print("[*] Analyzing composer style from MIDI files...")
        
        all_tempos = []
        all_keys = []
        all_time_sigs = []
        all_note_densities = []
        all_phrase_lengths = []
        all_dynamics = []
        
        for midi_file in tqdm(midi_files, desc="Analyzing style"):
            try:
                # Load with pretty_midi for detailed analysis
                pm = pretty_midi.PrettyMIDI(midi_file)
                
                # Tempo analysis
                if pm.tempo_changes:
                    all_tempos.extend([tc.tempo for tc in pm.tempo_changes])
                
                # Key signature analysis
                score = music21.converter.parse(midi_file)
                key = score.analyze('key')
                all_keys.append(str(key))
                
                # Time signature analysis
                time_sigs = [ts.ratioString for ts in score.getTimeSignatures()]
                all_time_sigs.extend(time_sigs)
                
                # Note density analysis
                total_notes = sum(len(track.notes) for track in pm.instruments)
                duration = pm.get_end_time()
                note_density = total_notes / duration if duration > 0 else 0
                all_note_densities.append(note_density)
                
                # Phrase length analysis
                phrases = self._extract_phrases(pm)
                all_phrase_lengths.extend([len(p) for p in phrases])
                
                # Dynamic analysis
                dynamics = self._extract_dynamics(pm)
                all_dynamics.extend(dynamics)
                
            except Exception as e:
                print(f"[-] Error analyzing {midi_file}: {e}")
                continue
        
        # Calculate style statistics
        avg_tempo = np.mean(all_tempos) if all_tempos else 120.0
        most_common_key = max(set(all_keys), key=all_keys.count) if all_keys else "C"
        most_common_time_sig = max(set(all_time_sigs), key=all_time_sigs.count) if all_time_sigs else "4/4"
        avg_note_density = np.mean(all_note_densities) if all_note_densities else 2.0
        avg_phrase_length = np.mean(all_phrase_lengths) if all_phrase_lengths else 8
        dynamic_range = (min(all_dynamics), max(all_dynamics)) if all_dynamics else (60, 100)
        
        # Extract chord progression patterns
        chord_patterns = self._analyze_chord_progressions(midi_files)
        
        # Extract rhythmic patterns
        rhythm_patterns = self._analyze_rhythmic_patterns(midi_files)
        
        return StyleAnalysis(
            avg_tempo=avg_tempo,
            key_signature=most_common_key,
            time_signature=most_common_time_sig,
            note_density=avg_note_density,
            chord_progression_patterns=chord_patterns,
            rhythmic_patterns=rhythm_patterns,
            dynamic_range=dynamic_range,
            phrase_lengths=all_phrase_lengths,
            articulation_style=self._determine_articulation_style(midi_files)
        )
    
    def _extract_phrases(self, pm: pretty_midi.PrettyMIDI) -> List[List]:
        """Extract musical phrases using silence detection"""
        phrases = []
        current_phrase = []
        
        for instrument in pm.instruments:
            for note in instrument.notes:
                # Simple phrase detection based on note gaps
                if current_phrase and note.start - current_phrase[-1].end > 0.5:
                    if len(current_phrase) > 2:  # Minimum phrase length
                        phrases.append(current_phrase)
                    current_phrase = []
                current_phrase.append(note)
        
        if len(current_phrase) > 2:
            phrases.append(current_phrase)
        
        return phrases
    
    def _extract_dynamics(self, pm: pretty_midi.PrettyMIDI) -> List[float]:
        """Extract dynamic (velocity) information"""
        dynamics = []
        for instrument in pm.instruments:
            for note in instrument.notes:
                dynamics.append(note.velocity)
        return dynamics
    
    def _analyze_chord_progressions(self, midi_files: List[str]) -> List[str]:
        """Analyze common chord progression patterns"""
        chord_patterns = []
        for midi_file in midi_files[:10]:  # Limit for performance
            try:
                score = music21.converter.parse(midi_file)
                chords = score.chordify()
                chord_symbols = [chord.figure for chord in chords.recurse().getElementsByClass('Chord')]
                if chord_symbols:
                    # Find common 3-4 chord progressions
                    for i in range(len(chord_symbols) - 3):
                        progression = ' '.join(chord_symbols[i:i+4])
                        chord_patterns.append(progression)
            except:
                continue
        
        # Return most common patterns
        pattern_counts = defaultdict(int)
        for pattern in chord_patterns:
            pattern_counts[pattern] += 1
        
        return [pattern for pattern, count in sorted(pattern_counts.items(), key=lambda x: x[1], reverse=True)[:10]]
    
    def _analyze_rhythmic_patterns(self, midi_files: List[str]) -> List[str]:
        """Analyze rhythmic patterns and syncopation"""
        rhythm_patterns = []
        for midi_file in midi_files[:10]:
            try:
                pm = pretty_midi.PrettyMIDI(midi_file)
                for instrument in pm.instruments:
                    # Analyze note timing patterns
                    note_times = [note.start for note in instrument.notes]
                    if len(note_times) > 4:
                        # Find common rhythmic intervals
                        intervals = np.diff(note_times)
                        common_intervals = np.bincount(np.round(intervals * 4).astype(int))
                        if len(common_intervals) > 0:
                            rhythm_patterns.append(str(common_intervals[:10].tolist()))
            except:
                continue
        
        return list(set(rhythm_patterns))[:10]
    
    def _determine_articulation_style(self, midi_files: List[str]) -> str:
        """Determine articulation style (legato, staccato, etc.)"""
        legato_count = 0
        staccato_count = 0
        
        for midi_file in midi_files[:5]:
            try:
                pm = pretty_midi.PrettyMIDI(midi_file)
                for instrument in pm.instruments:
                    for note in instrument.notes:
                        duration = note.end - note.start
                        # Simple articulation detection
                        if duration < 0.1:
                            staccato_count += 1
                        elif duration > 0.5:
                            legato_count += 1
            except:
                continue
        
        if staccato_count > legato_count:
            return "staccato"
        elif legato_count > staccato_count:
            return "legato"
        else:
            return "mixed"

class EnhancedMIDIProcessor:
    """Enhanced MIDI processing with style-aware preprocessing"""
    
    def __init__(self, style_analysis: StyleAnalysis):
        self.style = style_analysis
        self.quality_thresholds = {
            'min_notes': 10,
            'max_notes_per_second': 20,
            'min_duration': 2.0,
            'max_duration': 300.0
        }
    
    def preprocess_midi(self, midi_path: str) -> Optional[note_seq.NoteSequence]:
        """Enhanced preprocessing with style-aware modifications"""
        try:
            # Load with pretty_midi for detailed processing
            pm = pretty_midi.PrettyMIDI(midi_path)
            
            # Apply style-aware modifications
            self._apply_style_modifications(pm)
            
            # Convert to NoteSequence
            ns = midi_io.pretty_midi_to_note_sequence(pm)
            
            # Validate quality
            if not self._validate_sequence_quality(ns):
                return None
            
            # Apply additional enhancements
            ns = self._enhance_sequence(ns)
            
            return ns
            
        except Exception as e:
            print(f"[-] Error preprocessing {midi_path}: {e}")
            return None
    
    def _apply_style_modifications(self, pm: pretty_midi.PrettyMIDI):
        """Apply composer-specific style modifications"""
        # Normalize tempo to composer's average
        if pm.tempo_changes and abs(pm.tempo_changes[0].tempo - self.style.avg_tempo) > 20:
            tempo_ratio = self.style.avg_tempo / pm.tempo_changes[0].tempo
            for note in pm.instruments[0].notes:
                note.start *= tempo_ratio
                note.end *= tempo_ratio
        
        # Adjust note density if needed
        current_density = len(pm.instruments[0].notes) / pm.get_end_time()
        if abs(current_density - self.style.note_density) > 2.0:
            # Simple density adjustment (could be more sophisticated)
            pass
    
    def _validate_sequence_quality(self, ns: note_seq.NoteSequence) -> bool:
        """Validate sequence quality to avoid training on poor data"""
        if len(ns.notes) < self.quality_thresholds['min_notes']:
            return False
        
        if ns.total_time < self.quality_thresholds['min_duration']:
            return False
        
        if ns.total_time > self.quality_thresholds['max_duration']:
            return False
        
        note_density = len(ns.notes) / ns.total_time
        if note_density > self.quality_thresholds['max_notes_per_second']:
            return False
        
        return True
    
    def _enhance_sequence(self, ns: note_seq.NoteSequence) -> note_seq.NoteSequence:
        """Apply enhancements for better training"""
        # Add phrase markers
        ns = sequences_lib.add_control_changes(ns, 0, 0, [(0, 0)])
        
        # Ensure proper quantization
        ns = sequences_lib.quantize_note_sequence(ns, steps_per_quarter=4)
        
        return ns

class HumanLikeGenerator:
    """Generates human-like music with sophisticated controls"""
    
    def __init__(self, model_type: str = "music_transformer"):
        self.model_type = model_type
        self.generation_params = {
            'temperature': 1.0,
            'top_k': 40,
            'top_p': 0.95,
            'beam_size': 4,
            'branch_factor': 2,
            'steps_per_iteration': 1
        }
    
    def generate_with_style_awareness(self, estimator, model, primer_ns: note_seq.NoteSequence,
                                    style_analysis: StyleAnalysis, 
                                    total_seconds: float = 30.0) -> note_seq.NoteSequence:
        """Generate music with awareness of composer's style"""
        
        # Create enhanced generator options
        generator_options = generator_pb2.GeneratorOptions()
        generator_options.generate_sections.add(
            start_time=primer_ns.total_time,
            end_time=primer_ns.total_time + total_seconds
        )
        
        # Apply style-aware generation parameters
        self._apply_style_generation_params(generator_options, style_analysis)
        
        # Generate with multiple attempts for quality
        best_sequence = None
        best_score = -1
        
        for attempt in range(3):
            try:
                generated_ns = model.generate(primer_ns, generator_options, estimator=estimator)
                quality_score = self._evaluate_generation_quality(generated_ns, style_analysis)
                
                if quality_score > best_score:
                    best_score = quality_score
                    best_sequence = generated_ns
                    
            except Exception as e:
                print(f"[-] Generation attempt {attempt + 1} failed: {e}")
                continue
        
        return best_sequence if best_sequence else primer_ns
    
    def _apply_style_generation_params(self, generator_options: generator_pb2.GeneratorOptions,
                                     style_analysis: StyleAnalysis):
        """Apply composer-specific generation parameters"""
        
        # Adjust temperature based on composer's style
        if style_analysis.articulation_style == "staccato":
            generator_options.args['temperature'].float_value = 1.2  # More variation
        elif style_analysis.articulation_style == "legato":
            generator_options.args['temperature'].float_value = 0.8  # More consistent
        
        # Adjust based on note density
        if style_analysis.note_density > 5.0:
            generator_options.args['top_k'].int_value = 60  # More options for dense music
        else:
            generator_options.args['top_k'].int_value = 30  # Fewer options for sparse music
        
        # Add phrase awareness
        if hasattr(generator_options.args, 'phrase_length'):
            avg_phrase_length = np.mean(style_analysis.phrase_lengths) if style_analysis.phrase_lengths else 8
            generator_options.args['phrase_length'].int_value = int(avg_phrase_length)
    
    def _evaluate_generation_quality(self, ns: note_seq.NoteSequence, 
                                   style_analysis: StyleAnalysis) -> float:
        """Evaluate the quality of generated music"""
        score = 0.0
        
        # Check note density consistency
        generated_density = len(ns.notes) / ns.total_time
        density_diff = abs(generated_density - style_analysis.note_density)
        score += max(0, 10 - density_diff)
        
        # Check for reasonable note lengths
        note_lengths = [note.end_time - note.start_time for note in ns.notes]
        avg_length = np.mean(note_lengths)
        if 0.1 < avg_length < 2.0:
            score += 5
        
        # Check for variety in pitch
        pitches = [note.pitch for note in ns.notes]
        pitch_variety = len(set(pitches)) / len(pitches) if pitches else 0
        score += pitch_variety * 10
        
        # Check for reasonable velocity distribution
        velocities = [note.velocity for note in ns.notes]
        if velocities:
            velocity_std = np.std(velocities)
            if 10 < velocity_std < 40:
                score += 5
        
        return score

def load_config(config_path: str = 'magenta_config.yaml') -> TrainingConfig:
    """Load configuration from YAML file"""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return TrainingConfig(**config_dict)
    return TrainingConfig()

def setup_logging(log_level=logging.INFO):
    """Setup proper logging"""
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('magenta_training.log'),
            logging.StreamHandler()
        ]
    )

def validate_midi_file(midi_path):
    """Validate MIDI file before processing"""
    if not os.path.exists(midi_path):
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")
    
    try:
        # Test if file can be parsed
        test_ns = note_seq.midi_file_to_note_sequence(midi_path)
        if test_ns.total_time < 1.0:
            raise ValueError(f"MIDI file too short: {midi_path}")
        return True
    except Exception as e:
        raise ValueError(f"Invalid MIDI file {midi_path}: {e}")

def convert_midi_to_tfrecord(midi_dir, output_tfrecord):
    """Improved version with validation and progress tracking"""
    print(f"[*] Converting MIDI in '{midi_dir}' -> TFRecord: {output_tfrecord}")
    
    all_midis = glob.glob(os.path.join(midi_dir, '*.mid'))
    if not all_midis:
        raise FileNotFoundError(f"No MIDI files found in {midi_dir}")
    
    successful_conversions = 0
    failed_conversions = 0
    
    with note_sequence_io.RecordWriter(output_tfrecord) as writer:
        for i, midi_file in enumerate(all_midis, 1):
            try:
                print(f"[{i}/{len(all_midis)}] Processing: {os.path.basename(midi_file)}")
                ns = note_seq.midi_file_to_note_sequence(midi_file)
                
                # Validate sequence
                if ns.total_time < 1.0:
                    print(f"[-] Skipped {midi_file} (too short: {ns.total_time:.2f}s)")
                    failed_conversions += 1
                    continue
                
                writer.write(ns)
                successful_conversions += 1
                print(f"[+] Converted: {os.path.basename(midi_file)} ({ns.total_time:.2f}s)")
                
            except Exception as e:
                print(f"[-] Failed {os.path.basename(midi_file)}: {e}")
                failed_conversions += 1
    
    print(f"[*] Conversion complete: {successful_conversions} successful, {failed_conversions} failed")
    return successful_conversions > 0

def train_model(tfrecord_path, logdir, steps=2000):
    """Improved training with progress tracking"""
    logging.info(f"Starting training: {steps} steps")
    
    # Add checkpoint saving
    checkpoint_dir = os.path.join(logdir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Add early stopping
    early_stopping_hook = tf.estimator.experimental.stop_if_no_increase_hook(
        estimator, metric_name='loss', max_steps_without_increase=500
    )
    
    # Train with progress tracking
    estimator.train(
        input_fn=input_fn, 
        steps=steps,
        hooks=[early_stopping_hook]
    )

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

def generate_with_controls(estimator, model, primer_midi, output_midi, 
                          temperature=1.0, top_k=40, top_p=0.95, 
                          total_seconds=8.0):
    """Generate with more control parameters"""
    primer_ns = note_seq.midi_file_to_note_sequence(primer_midi)
    
    generator_options = generator_pb2.GeneratorOptions()
    generator_options.generate_sections.add(
        start_time=primer_ns.total_time,
        end_time=primer_ns.total_time + total_seconds
    )
    
    # Add generation controls
    generator_options.args['temperature'].float_value = temperature
    generator_options.args['top_k'].int_value = top_k
    generator_options.args['top_p'].float_value = top_p
    
    generated_ns = model.generate(primer_ns, generator_options, estimator=estimator)
    note_seq.sequence_proto_to_midi_file(generated_ns, output_midi)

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

def evaluate_model(estimator, model, test_tfrecord, output_dir):
    """Evaluate model performance"""
    logging.info("Evaluating model...")
    
    # Generate multiple samples for evaluation
    evaluation_results = []
    for i in range(5):
        try:
            # Generate sample
            generated_ns = generate_sample(estimator, model)
            
            # Calculate metrics
            metrics = calculate_music_metrics(generated_ns)
            evaluation_results.append(metrics)
            
        except Exception as e:
            logging.error(f"Evaluation sample {i} failed: {e}")
    
    # Save evaluation report
    save_evaluation_report(evaluation_results, output_dir)

def optimize_data_pipeline(tfrecord_path, batch_size=32, prefetch=2):
    """Optimized data pipeline for better performance"""
    dataset = tf.data.TFRecordDataset([tfrecord_path])
    dataset = dataset.map(
        lambda x: tf.py_function(_parse_note_sequence, [x], [tf.string]),
        num_parallel_calls=tf.data.experimental.AUTOTUNE
    )
    dataset = dataset.shuffle(buffer_size=1000)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(prefetch)
    return dataset

def train_model_with_checkpoints(tfrecord_path, logdir, steps=2000):
    """Training with checkpoint saving and resume capability"""
    checkpoint_path = os.path.join(logdir, 'model.ckpt')
    
    # Check if we can resume training
    if tf.train.checkpoint_exists(checkpoint_path):
        logging.info(f"Resuming training from checkpoint: {checkpoint_path}")
        start_step = get_latest_checkpoint_step(logdir)
    else:
        start_step = 0
    
    # Continue training
    estimator.train(
        input_fn=input_fn,
        steps=steps,
        starting_ckpt=checkpoint_path if start_step > 0 else None
    )

def convert_midi_to_tfrecord_enhanced(midi_dir: str, output_tfrecord: str, 
                                    style_analyzer: StyleAnalyzer) -> bool:
    """Enhanced MIDI conversion with style analysis"""
    print(f"[*] Enhanced MIDI conversion: '{midi_dir}' -> {output_tfrecord}")
    
    all_midis = glob.glob(os.path.join(midi_dir, '*.mid'))
    if not all_midis:
        raise FileNotFoundError(f"No MIDI files found in {midi_dir}")
    
    # Analyze composer style
    style_analysis = style_analyzer.analyze_composer_style(all_midis)
    print(f"[*] Style analysis complete:")
    print(f"    - Average tempo: {style_analysis.avg_tempo:.1f} BPM")
    print(f"    - Key signature: {style_analysis.key_signature}")
    print(f"    - Note density: {style_analysis.note_density:.2f} notes/sec")
    print(f"    - Articulation: {style_analysis.articulation_style}")
    
    # Initialize enhanced processor
    processor = EnhancedMIDIProcessor(style_analysis)
    
    successful_conversions = 0
    failed_conversions = 0
    
    with note_sequence_io.RecordWriter(output_tfrecord) as writer:
        for i, midi_file in enumerate(tqdm(all_midis, desc="Converting MIDI")):
            try:
                # Enhanced preprocessing
                ns = processor.preprocess_midi(midi_file)
                
                if ns is None:
                    print(f"[-] Skipped {os.path.basename(midi_file)} (quality check failed)")
                    failed_conversions += 1
                    continue
                
                writer.write(ns)
                successful_conversions += 1
                
            except Exception as e:
                print(f"[-] Failed {os.path.basename(midi_file)}: {e}")
                failed_conversions += 1
    
    print(f"[*] Enhanced conversion complete: {successful_conversions} successful, {failed_conversions} failed")
    
    # Save style analysis for later use
    with open(output_tfrecord.replace('.tfrecord', '_style.json'), 'w') as f:
        json.dump({
            'avg_tempo': style_analysis.avg_tempo,
            'key_signature': style_analysis.key_signature,
            'note_density': style_analysis.note_density,
            'articulation_style': style_analysis.articulation_style,
            'chord_patterns': style_analysis.chord_progression_patterns[:5],
            'rhythm_patterns': style_analysis.rhythmic_patterns[:5]
        }, f, indent=2)
    
    return successful_conversions > 0

def train_enhanced_model(tfrecord_path: str, logdir: str, config: TrainingConfig, 
                        steps: int = 2000) -> Tuple[tf.estimator.Estimator, any]:
    """Enhanced training with better model selection and configuration"""
    
    print(f"[*] Training enhanced model: {config.model_type}")
    
    if config.model_type == "music_transformer":
        # Music Transformer for more sophisticated generation
        model = music_transformer_sequence_generator.MusicTransformerSequenceGenerator(
            model=music_transformer_sequence_generator.MusicTransformer(),
            details=music_transformer_sequence_generator.MusicTransformerSequenceGenerator.Details(),
            steps_per_quarter=4,
            num_velocity_bins=32
        )
    elif config.model_type == "melody_rnn":
        # Melody RNN for melodic focus
        model = melody_rnn_sequence_generator.MelodyRnnSequenceGenerator(
            model=melody_rnn_sequence_generator.MelodyRnnModel(),
            details=melody_rnn_sequence_generator.MelodyRnnSequenceGenerator.Details(),
            steps_per_quarter=4
        )
    else:
        # Default to Polyphony RNN
        model = polyphony_rnn_sequence_generator.PolyphonyRnnSequenceGenerator(
            model=polyphony_rnn_sequence_generator.PolyphonyRnnModel(),
            details=polyphony_rnn_sequence_generator.PolyphonyRnnSequenceGenerator.Details(),
            steps_per_quarter=4
        )
    
    # Enhanced training configuration
    estimator = tf.estimator.Estimator(
        model_fn=model._model_fn,
        model_dir=logdir,
        config=tf.estimator.RunConfig(
            save_checkpoints_steps=100,
            keep_checkpoint_max=3,
            log_step_count_steps=50
        )
    )
    
    # Train with enhanced monitoring
    estimator.train(
        input_fn=lambda: model._input_fn(tfrecord_path, config.batch_size),
        steps=steps
    )
    
    return estimator, model

@dataclass
class HumanPlayingConstraints:
    """Realistic human playing constraints to prevent unplayable music"""
    min_note_duration: float = 0.0625  # 16th note at 60 BPM (minimum playable)
    max_note_duration: float = 8.0     # Whole note (maximum reasonable)
    min_rest_duration: float = 0.03125 # 32nd rest (minimum meaningful)
    max_notes_per_second: float = 8.0  # Maximum playable note density
    max_consecutive_fast_notes: int = 4 # Max consecutive 16th notes
    min_velocity: int = 20             # Minimum meaningful velocity
    max_velocity: int = 127            # Maximum velocity
    realistic_timing_tolerance: float = 0.02  # 20ms timing tolerance

class NoteDurationFilter:
    """Filters out unplayable note durations and applies human constraints"""
    
    def __init__(self, constraints: HumanPlayingConstraints):
        self.constraints = constraints
        self.fast_note_threshold = 0.125  # 8th note threshold for "fast" notes
        
    def filter_note_sequence(self, ns: note_seq.NoteSequence) -> note_seq.NoteSequence:
        """Apply human playing constraints to a note sequence"""
        print("[*] Applying human playing constraints...")
        
        # Create a new sequence with filtered notes
        filtered_notes = []
        removed_count = 0
        
        for note in ns.notes:
            duration = note.end_time - note.start_time
            
            # Check if note duration is humanly playable
            if self._is_humanly_playable(note, duration):
                filtered_notes.append(note)
            else:
                removed_count += 1
                print(f"[-] Removed unplayable note: {duration:.4f}s (pitch: {note.pitch})")
        
        # Apply additional humanization
        filtered_notes = self._apply_humanization(filtered_notes)
        
        # Create new sequence
        filtered_ns = note_seq.NoteSequence()
        filtered_ns.ticks_per_quarter = ns.ticks_per_quarter
        filtered_ns.total_time = ns.total_time
        
        # Add filtered notes
        for note in filtered_notes:
            new_note = filtered_ns.notes.add()
            new_note.CopyFrom(note)
        
        # Copy other sequence properties
        for control_change in ns.control_changes:
            new_control = filtered_ns.control_changes.add()
            new_control.CopyFrom(control_change)
        
        for tempo in ns.tempos:
            new_tempo = filtered_ns.tempos.add()
            new_tempo.CopyFrom(tempo)
        
        print(f"[*] Human constraints applied: {removed_count} unplayable notes removed")
        return filtered_ns
    
    def _is_humanly_playable(self, note, duration: float) -> bool:
        """Check if a note is humanly playable"""
        
        # 1. Duration constraints
        if duration < self.constraints.min_note_duration:
            return False
        
        if duration > self.constraints.max_note_duration:
            return False
        
        # 2. Velocity constraints
        if note.velocity < self.constraints.min_velocity:
            return False
        
        if note.velocity > self.constraints.max_velocity:
            return False
        
        # 3. Check for impossibly fast notes (128th, 256th, etc.)
        if duration < 0.03125:  # Faster than 32nd note
            return False
        
        # 4. Check for unrealistic note density
        # This will be handled in the sequence-level analysis
        
        return True
    
    def _apply_humanization(self, notes: List) -> List:
        """Apply human-like modifications to make notes more realistic"""
        humanized_notes = []
        
        for i, note in enumerate(notes):
            # 1. Ensure minimum note duration for playability
            duration = note.end_time - note.start_time
            if duration < self.constraints.min_note_duration:
                # Extend the note to minimum playable duration
                note.end_time = note.start_time + self.constraints.min_note_duration
            
            # 2. Add realistic timing variations
            timing_variation = np.random.normal(0, self.constraints.realistic_timing_tolerance)
            note.start_time += timing_variation
            note.end_time += timing_variation
            
            # Ensure timing stays positive
            note.start_time = max(0, note.start_time)
            note.end_time = max(note.start_time + self.constraints.min_note_duration, note.end_time)
            
            # 3. Adjust velocity for more realistic dynamics
            if note.velocity < 40:
                note.velocity = min(127, note.velocity + np.random.randint(10, 30))
            
            humanized_notes.append(note)
        
        return humanized_notes
    
    def analyze_note_density(self, notes: List, time_window: float = 1.0) -> Dict:
        """Analyze note density to detect unplayable passages"""
        if not notes:
            return {"max_density": 0, "problematic_sections": []}
        
        # Group notes by time windows
        time_sections = defaultdict(list)
        for note in notes:
            section_start = int(note.start_time / time_window)
            time_sections[section_start].append(note)
        
        max_density = 0
        problematic_sections = []
        
        for section_start, section_notes in time_sections.items():
            density = len(section_notes) / time_window
            
            if density > self.constraints.max_notes_per_second:
                problematic_sections.append({
                    'start_time': section_start * time_window,
                    'end_time': (section_start + 1) * time_window,
                    'density': density,
                    'note_count': len(section_notes)
                })
            
            max_density = max(max_density, density)
        
        return {
            "max_density": max_density,
            "problematic_sections": problematic_sections
        }

def _post_process_for_human_like_qualities(ns: note_seq.NoteSequence, 
                                         style_analysis: StyleAnalysis) -> note_seq.NoteSequence:
    """Post-process generated music to make it more human-like"""
    
    # Initialize human playing constraints
    constraints = HumanPlayingConstraints()
    
    # Adjust constraints based on style
    if style_analysis.articulation_style == "staccato":
        constraints.min_note_duration = 0.03125  # Allow shorter notes for staccato
        constraints.max_notes_per_second = 12.0  # Higher density for staccato
    elif style_analysis.articulation_style == "legato":
        constraints.min_note_duration = 0.125    # Longer minimum for legato
        constraints.max_notes_per_second = 6.0   # Lower density for legato
    
    # Initialize note duration filter
    duration_filter = NoteDurationFilter(constraints)
    
    # Apply human playing constraints
    ns = duration_filter.filter_note_sequence(ns)
    
    # Analyze note density
    density_analysis = duration_filter.analyze_note_density(ns.notes)
    
    if density_analysis["problematic_sections"]:
        print(f"[!] Found {len(density_analysis['problematic_sections'])} sections with unplayable note density")
        for section in density_analysis["problematic_sections"][:3]:  # Show first 3
            print(f"    - {section['start_time']:.1f}s to {section['end_time']:.1f}s: "
                  f"{section['density']:.1f} notes/sec ({section['note_count']} notes)")
    
    # Add slight timing variations (humanization)
    for note in ns.notes:
        # Add small random timing variations (±50ms)
        timing_variation = np.random.normal(0, 0.05)
        note.start_time += timing_variation
        note.end_time += timing_variation
        
        # Ensure timing stays positive and meets minimum duration
        note.start_time = max(0, note.start_time)
        note.end_time = max(note.start_time + constraints.min_note_duration, note.end_time)
    
    # Add velocity variations based on style
    for note in ns.notes:
        if style_analysis.articulation_style == "staccato":
            # Staccato notes tend to have more velocity variation
            velocity_variation = np.random.normal(0, 15)
        else:
            # Legato notes have more consistent velocity
            velocity_variation = np.random.normal(0, 8)
        
        note.velocity = np.clip(note.velocity + velocity_variation, 
                              constraints.min_velocity, 
                              constraints.max_velocity)
    
    # Add phrase-based dynamics
    phrase_length = np.mean(style_analysis.phrase_lengths) if style_analysis.phrase_lengths else 8
    for i, note in enumerate(ns.notes):
        phrase_position = (i % int(phrase_length)) / phrase_length
        # Create natural phrase dynamics (crescendo/decrescendo)
        dynamic_factor = 1.0 + 0.2 * np.sin(phrase_position * 2 * np.pi)
        note.velocity = int(np.clip(note.velocity * dynamic_factor, 
                                  constraints.min_velocity, 
                                  constraints.max_velocity))
    
    return ns

def validate_generated_music(midi_path: str) -> Tuple[bool, str]:
    """Enhanced validation for human-like music quality with playability checks"""
    try:
        ns = note_seq.midi_file_to_note_sequence(midi_path)
        
        # Basic quality checks
        if ns.total_time < 2.0:
            return False, "Generated music too short"
        
        if len(ns.notes) < 10:
            return False, "Too few notes generated"
        
        # Human-like quality checks
        note_density = len(ns.notes) / ns.total_time
        if note_density < 0.5 or note_density > 20:
            return False, f"Unreasonable note density: {note_density:.2f}"
        
        # Check for unplayable note durations
        constraints = HumanPlayingConstraints()
        duration_filter = NoteDurationFilter(constraints)
        
        unplayable_notes = 0
        for note in ns.notes:
            duration = note.end_time - note.start_time
            if not duration_filter._is_humanly_playable(note, duration):
                unplayable_notes += 1
        
        if unplayable_notes > len(ns.notes) * 0.1:  # More than 10% unplayable
            return False, f"Too many unplayable notes: {unplayable_notes}/{len(ns.notes)}"
        
        # Check for rhythmic variety
        note_lengths = [note.end_time - note.start_time for note in ns.notes]
        length_variety = np.std(note_lengths)
        if length_variety < 0.1:
            return False, "Too uniform note lengths (robotic)"
        
        # Check for pitch variety
        pitches = [note.pitch for note in ns.notes]
        pitch_range = max(pitches) - min(pitches)
        if pitch_range < 12:  # Less than one octave
            return False, "Too limited pitch range"
        
        # Check for velocity variety
        velocities = [note.velocity for note in ns.notes]
        velocity_variety = np.std(velocities)
        if velocity_variety < 5:
            return False, "Too uniform velocities (robotic)"
        
        # Check for reasonable note overlaps (polyphony)
        overlapping_notes = 0
        for i, note1 in enumerate(ns.notes):
            for note2 in ns.notes[i+1:]:
                if (note1.start_time < note2.end_time and 
                    note2.start_time < note1.end_time):
                    overlapping_notes += 1
        
        if overlapping_notes < len(ns.notes) * 0.1:
            return False, "Too little polyphony (monophonic-like)"
        
        # Check for impossibly fast passages
        density_analysis = duration_filter.analyze_note_density(ns.notes)
        if density_analysis["max_density"] > constraints.max_notes_per_second:
            return False, f"Unplayable note density: {density_analysis['max_density']:.1f} notes/sec"
        
        return True, "Human-like quality check passed"
        
    except Exception as e:
        return False, f"Validation failed: {e}"

def generate_human_like_music(estimator, model, primer_midi: str, output_midi: str,
                            style_analysis: StyleAnalysis, total_seconds: float = 30.0):
    """Generate human-like music with sophisticated controls and playability constraints"""
    
    print(f"[*] Generating human-like music from primer: {primer_midi}")
    
    # Load primer
    primer_ns = note_seq.midi_file_to_note_sequence(primer_midi)
    
    # Initialize human playing constraints
    constraints = HumanPlayingConstraints()
    
    # Adjust constraints based on style
    if style_analysis.articulation_style == "staccato":
        constraints.min_note_duration = 0.03125  # Allow shorter notes for staccato
        constraints.max_notes_per_second = 12.0  # Higher density for staccato
    elif style_analysis.articulation_style == "legato":
        constraints.min_note_duration = 0.125    # Longer minimum for legato
        constraints.max_notes_per_second = 6.0   # Lower density for legato
    
    # Initialize human-like generator
    generator = HumanLikeGenerator(model_type="music_transformer")
    
    # Generate with style awareness
    generated_ns = generator.generate_with_style_awareness(
        estimator=estimator,
        model=model,
        primer_ns=primer_ns,
        style_analysis=style_analysis,
        total_seconds=total_seconds
    )
    
    # Apply playability constraints before post-processing
    duration_filter = NoteDurationFilter(constraints)
    generated_ns = duration_filter.filter_note_sequence(generated_ns)
    
    # Post-process for human-like qualities
    generated_ns = _post_process_for_human_like_qualities(generated_ns, style_analysis)
    
    # Save result
    note_seq.sequence_proto_to_midi_file(generated_ns, output_midi)
    print(f"[*] Human-like music generated: {output_midi}")
    
    # Validate quality
    is_good, message = validate_generated_music(output_midi)
    if is_good:
        print(f"[+] Quality check passed: {message}")
    else:
        print(f"[-] Quality check failed: {message}")
    
    # Print playability statistics
    print(f"[*] Playability Statistics:")
    print(f"    - Total notes: {len(generated_ns.notes)}")
    print(f"    - Average note duration: {np.mean([n.end_time - n.start_time for n in generated_ns.notes]):.3f}s")
    print(f"    - Note density: {len(generated_ns.notes) / generated_ns.total_time:.1f} notes/sec")
    print(f"    - Velocity range: {min([n.velocity for n in generated_ns.notes])}-{max([n.velocity for n in generated_ns.notes])}")

def main():
    parser = argparse.ArgumentParser(
        description="Enhanced Human-Like Magenta AI Music Generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --midi_dir ./chopin --primer_midi nocturne_start.mid --model_type music_transformer
  %(prog)s --midi_dir ./jazz --primer_midi jazz_intro.mid --temperature 1.2 --style_aware
        """
    )
    
    # Enhanced arguments
    parser.add_argument('--midi_dir', type=str, required=True,
                       help='Directory containing MIDI files for training')
    parser.add_argument('--primer_midi', type=str, required=True,
                       help='Primer MIDI file for generation')
    parser.add_argument('--output_midi', type=str, default='generated_human_like.mid',
                       help='Output MIDI file path')
    parser.add_argument('--model_type', type=str, default='music_transformer',
                       choices=['music_transformer', 'melody_rnn', 'polyphony_rnn'],
                       help='Model architecture for generation')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Generation temperature (0.1-2.0)')
    parser.add_argument('--train_steps', type=int, default=2000,
                       help='Number of training steps')
    parser.add_argument('--gen_seconds', type=float, default=30.0,
                       help='Seconds of music to generate')
    parser.add_argument('--style_aware', action='store_true',
                       help='Enable style-aware generation')
    parser.add_argument('--config', type=str, default='magenta_config.yaml',
                       help='Configuration file path')

    args = parser.parse_args()

    # Setup
    setup_logging()
    config = load_config(args.config)
    config.model_type = args.model_type
    config.temperature = args.temperature

    # Initialize style analyzer
    style_analyzer = StyleAnalyzer()
    
    # Output paths
    tfrecord_path = f"{args.midi_dir}_enhanced.tfrecord"
    logdir = f"logs_{args.model_type}"
    
    # 1) Enhanced MIDI conversion with style analysis
    if not convert_midi_to_tfrecord_enhanced(args.midi_dir, tfrecord_path, style_analyzer):
        print("[-] Failed to convert MIDI files")
        return

    # 2) Enhanced training
    estimator, model = train_enhanced_model(
        tfrecord_path=tfrecord_path,
        logdir=logdir,
        config=config,
        steps=args.train_steps
    )

    # 3) Load style analysis for generation
    style_file = tfrecord_path.replace('.tfrecord', '_style.json')
    if os.path.exists(style_file) and args.style_aware:
        with open(style_file, 'r') as f:
            style_data = json.load(f)
            style_analysis = StyleAnalysis(
                avg_tempo=style_data['avg_tempo'],
                key_signature=style_data['key_signature'],
                note_density=style_data['note_density'],
                articulation_style=style_data['articulation_style'],
                chord_progression_patterns=style_data.get('chord_patterns', []),
                rhythmic_patterns=style_data.get('rhythm_patterns', []),
                dynamic_range=(60, 100),
                phrase_lengths=[8],
                time_signature="4/4"
            )
    else:
        # Default style analysis
        style_analysis = StyleAnalysis(
            avg_tempo=120.0,
            key_signature="C",
            time_signature="4/4",
            note_density=2.0,
            chord_progression_patterns=[],
            rhythmic_patterns=[],
            dynamic_range=(60, 100),
            phrase_lengths=[8],
            articulation_style="mixed"
        )

    # 4) Generate human-like music
    generate_human_like_music(
        estimator=estimator,
        model=model,
        primer_midi=args.primer_midi,
        output_midi=args.output_midi,
        style_analysis=style_analysis,
        total_seconds=args.gen_seconds
    )

    # 5) Convert to MusicXML
    xml_output = args.output_midi.replace('.mid', '.xml')
    midi_to_musicxml(args.output_midi, xml_output)
    
    print("[*] Enhanced human-like music generation complete!")
    print(f"[*] Generated files:")
    print(f"    - MIDI: {args.output_midi}")
    print(f"    - MusicXML: {xml_output}")
    print(f"    - Style analysis: {style_file}")

if __name__ == "__main__":
    main()
