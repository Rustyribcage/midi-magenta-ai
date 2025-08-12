import os
import glob
import argparse
from typing import List

import torch
from transformers import GPT2LMHeadModel, GPT2Config

import miditoolkit
from miditok import REMI, TokenizerConfig, MusicTokenizer

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(THIS_DIR, 'Midi_magenta', 'model', 'gpt2_remi')
TOKENIZER_PATH = os.path.join(THIS_DIR, 'Midi_magenta', 'tokenizer_remi.json')


def _pick_primer(midi_dir: str) -> str:
    candidates = sorted(glob.glob(os.path.join(midi_dir, '*.mid')))
    if not candidates:
        raise FileNotFoundError(f"No MIDI files found in {midi_dir}")
    return candidates[0]


def load_tokenizer() -> MusicTokenizer:
    cfg = TokenizerConfig()
    tokenizer = REMI(cfg)
    tokenizer.load_params(TOKENIZER_PATH)
    return tokenizer


def load_model(vocab_size: int) -> GPT2LMHeadModel:
    config_path = os.path.join(MODEL_DIR, 'config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing model config at {config_path}")
    config = GPT2Config.from_json_file(config_path)
    # Ensure vocab size matches tokenizer
    config.vocab_size = vocab_size
    model = GPT2LMHeadModel(config)
    # If you have weights, place them as pytorch_model.bin in MODEL_DIR
    weights_path = os.path.join(MODEL_DIR, 'pytorch_model.bin')
    if os.path.exists(weights_path):
        state = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(state, strict=False)
    model.eval()
    return model


def tokens_to_midi(tokenizer: MusicTokenizer, tokens: List[int], out_path: str):
    # miditok decodes into miditoolkit.MidiFile
    midi_obj = tokenizer.tokens_to_midi([tokens])
    if isinstance(midi_obj, list):
        midi = midi_obj[0]
    else:
        midi = midi_obj
    assert isinstance(midi, miditoolkit.MidiFile)
    midi.dump(out_path)


def midi_to_tokens(tokenizer: MusicTokenizer, midi_path: str) -> List[int]:
    midi = miditoolkit.MidiFile(midi_path)
    encoded = tokenizer.midi_to_tokens(midi)
    # encoded can be a list for each track; take first stream
    if isinstance(encoded, list) and len(encoded) > 0 and isinstance(encoded[0], list):
        return encoded[0]
    return encoded


def generate_tokens(model: GPT2LMHeadModel, primer_ids: List[int], max_new_tokens: int = 256, temperature: float = 1.0, top_k: int = 50, top_p: float = 0.95) -> List[int]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    input_ids = torch.tensor([primer_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            pad_token_id=None,
            eos_token_id=None
        )
    return out[0].tolist()


def main():
    parser = argparse.ArgumentParser(description='REMI GPT-2 MIDI generation (no TensorFlow, Windows-friendly)')
    parser.add_argument('--midi_dir', type=str, default=os.path.join(THIS_DIR, 'MIDI_examples'))
    parser.add_argument('--primer_midi', type=str, default=None)
    parser.add_argument('--output_midi', type=str, default=os.path.join(THIS_DIR, 'MIDI_examples', 'generated_remi_gpt2.mid'))
    parser.add_argument('--max_new_tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--top_p', type=float, default=0.95)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_midi), exist_ok=True)

    tokenizer = load_tokenizer()
    model = load_model(vocab_size=tokenizer.len_vocab)

    primer = args.primer_midi or _pick_primer(args.midi_dir)
    primer_ids = midi_to_tokens(tokenizer, primer)

    gen_ids = generate_tokens(
        model=model,
        primer_ids=primer_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p
    )

    tokens_to_midi(tokenizer, gen_ids, args.output_midi)
    print(f"[+] Done. Output: {args.output_midi}")


if __name__ == '__main__':
    main()


