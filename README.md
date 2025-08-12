# Music Python Utilities

This repository contains scripts for MIDI generation and related tooling.

## Key script

- `MIDI_REMI_GPT2_generate.py`: Generate MIDI using a GPT-2 model with REMI tokenization (PyTorch-only, Windows-friendly).

## Quick start

```bash
python MIDI_REMI_GPT2_generate.py --midi_dir ./MIDI_examples --output_midi ./MIDI_examples/outputs/generated.mid
```

Requires `miditoolkit`, `miditok`, `torch`, and `transformers`.
# Trival edit to update git.