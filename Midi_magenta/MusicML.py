#!/usr/bin/env python3

"""
MusicML.py

Lightweight MIDI player: https://app.midiano.com

Minimal miditok + Hugging Face Transformers pipeline:
- Tokenize MIDI files from Music/MIDI_examples using REMI
- Train a small GPT-2 causal LM
- Generate a new MIDI sample to Music/MIDI_examples/outputs/

CLI:
  python3 Music/Midi_magenta/MusicML.py train   # build tokens, train model
  python3 Music/Midi_magenta/MusicML.py sample  # load model, generate MIDI

Defaults assume this repo layout:
  Music/
    MIDI_examples/
    Midi_magenta/MusicML.py
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

# Soft imports with helpful errors
try:
    from miditoolkit import MidiFile
except Exception as e:  # pragma: no cover
    MidiFile = None
try:
    from symusic.core import ScoreTick
except Exception:
    ScoreTick = None
try:
    from miditok import REMI, Octuple, TokenizerConfig
except Exception as e:  # pragma: no cover
    REMI = None
    Octuple = None
    TokenizerConfig = None
try:
    import numpy as np
except Exception as e:  # pragma: no cover
    np = None
try:
    import torch
    from torch.utils.data import Dataset
except Exception as e:  # pragma: no cover
    torch = None
    Dataset = object
# Ensure TF is disabled for transformers to avoid Keras 3 dependency
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
GPT2Config = None
GPT2LMHeadModel = None
Trainer = None
TrainingArguments = None


# ─── PATHS ──────────────────────────────────────────────────────────────────────
THIS_FILE = Path(__file__).resolve()
MUSIC_DIR = THIS_FILE.parent.parent  # Music/
MIDI_DIR = MUSIC_DIR / "MIDI_examples"
OUTPUT_DIR = MIDI_DIR / "outputs"
WORK_DIR = THIS_FILE.parent  # Music/Midi_magenta
CACHE_DIR = WORK_DIR / "cache"
MODEL_DIR = WORK_DIR / "model"
TOKENIZER_JSON = WORK_DIR / "tokenizer_remi.json"

for d in [OUTPUT_DIR, CACHE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─── UTILS ──────────────────────────────────────────────────────────────────────
def require(pkgs: List[Tuple[object, str]]):
    missing = [name for mod, name in pkgs if mod is None]
    if missing:
        msg = (
            "Missing dependencies: " + ", ".join(missing) +
            "\nInstall via: pip install -r Music/Midi_magenta/requirements.txt"
        )
        raise SystemExit(msg)


def list_midis(midi_dir: Path) -> List[Path]:
    files = []
    for ext in ("*.mid", "*.midi"):
        files.extend(sorted(midi_dir.glob(ext)))
    return files


# ─── TOKENIZATION ───────────────────────────────────────────────────────────────
def build_tokenizer():
    require([((REMI or Octuple), "miditok"), (TokenizerConfig, "miditok"), (MidiFile, "miditoolkit")])
    # miditok v3: pass params via constructor (attributes are immutable)
    config = TokenizerConfig(
        max_num_pos_per_beat=8,
        using_note_duration_tokens=True,
    )
    # Allow switching tokenization via env
    tok_name = os.getenv("MUSICML_TOKENIZER", "Octuple").lower()
    if tok_name == "remi" or Octuple is None:
        tokenizer = REMI(config)
    else:
        # Instantiate Octuple with config only (avoid unsupported kwargs in this version)
        tokenizer = Octuple(config)
    try:
        # Save config JSON for reproducibility
        config.save_to_json(str(TOKENIZER_JSON))
    except Exception:
        pass
    return tokenizer


def load_training_tokenizer():
    """Load the tokenizer used at training time (locks to REMI for this model)."""
    require([(TokenizerConfig, "miditok"), (MidiFile, "miditoolkit")])
    # Model dir for this run
    model_dir = MODEL_DIR / "gpt2_remi"
    cfg_path = model_dir / "tokenizer_path.txt"
    try:
        if cfg_path.exists():
            with open(cfg_path, "r") as f:
                cfg_json = f.read().strip()
            cfg = TokenizerConfig.load_from_json(cfg_json)
            # This model was trained on REMI; instantiate REMI regardless of env
            return REMI(cfg)
    except Exception:
        pass
    # Fallback to default REMI
    return build_tokenizer() if isinstance(build_tokenizer, object) else REMI(TokenizerConfig())


def _transpose_score(score: ScoreTick, semitones: int) -> ScoreTick:
    dup = score.copy() if hasattr(score, "copy") else ScoreTick.from_midi(score.dumps_midi())
    # symusic ScoreTick has shift_pitch
    if hasattr(dup, "shift_pitch"):
        dup.shift_pitch(semitones)
    return dup


def _jitter_score(score: ScoreTick, max_ticks: int, max_vel: int) -> ScoreTick:
    dup = score.copy() if hasattr(score, "copy") else ScoreTick.from_midi(score.dumps_midi())
    # Apply small global time and velocity shifts to add variety without breaking rhythm
    import random as _r
    dt = _r.randint(-max_ticks, max_ticks) if max_ticks > 0 else 0
    dv = _r.randint(-max_vel, max_vel) if max_vel > 0 else 0
    if dt != 0 and hasattr(dup, "shift_time"):
        dup.shift_time(dt)
    if dv != 0 and hasattr(dup, "shift_velocity"):
        dup.shift_velocity(dv)
    return dup


def tokenize_corpus(tokenizer: REMI, midi_paths: List[Path], cache_npz: Path) -> List[List[int]]:
    require([(np, "numpy")])
    # Try cache unless rebuild requested or augmentation enabled
    rebuild = os.getenv("MUSICML_REBUILD_CACHE", "0") == "1"
    aug_steps = int(os.getenv("MUSICML_AUG_STEPS", "0"))
    if cache_npz.exists() and not rebuild and aug_steps == 0 and int(os.getenv("MUSICML_JITTER_COPIES", "0")) == 0:
        try:
            data = np.load(cache_npz, allow_pickle=True)
            seqs = data["seqs"].tolist()
            if isinstance(seqs, list) and len(seqs) > 0:
                print(f"📦 Loaded cached tokens: {len(seqs)} sequences from {cache_npz}")
                return seqs
        except Exception:
            pass

    sequences: List[List[int]] = []
    for p in midi_paths:
        try:
            # Prefer symusic loader for robust augmentation
            score = None
            if ScoreTick is not None:
                with open(str(p), 'rb') as fh:
                    data = fh.read()
                # strict_mode False for resilience on imperfect MIDIs
                score = ScoreTick.from_midi(data, False)
            variants = []
            if score is not None:
                variants.append(score)
                if aug_steps > 0:
                    for s in range(1, aug_steps + 1):
                        variants.append(_transpose_score(score, s))
                        variants.append(_transpose_score(score, -s))
                # Jitter augmentation on base score and transposed
                jitter_copies = int(os.getenv("MUSICML_JITTER_COPIES", "0"))
                max_ticks = int(os.getenv("MUSICML_JITTER_TICKS", "12"))
                max_vel = int(os.getenv("MUSICML_JITTER_VEL", "6"))
                if jitter_copies > 0:
                    base_list = list(variants)
                    for sc in base_list:
                        for _ in range(jitter_copies):
                            variants.append(_jitter_score(sc, max_ticks, max_vel))
            else:
                # Fallback: miditoolkit without augmentation
                midi = MidiFile(str(p))
                variants.append(midi)

            for item in variants:
                try:
                    tokens = tokenizer(item)
                except Exception as ex:
                    print(f"⚠️  Skipping variant due to tokenization error: {ex}")
                    continue
            # tokens can be single-track Tokens or list of Tokens per track
            ids: List[int] = []
            try:
                if isinstance(tokens, list):
                    for t in tokens:
                        ids.extend(list(getattr(t, 'ids', [])))
                else:
                    ids = list(getattr(tokens, 'ids', []))
            except Exception:
                # Fallback: try direct list(int)
                try:
                    ids = [int(x) for x in tokens]
                except Exception:
                    ids = []
                
            if len(ids) > 0:
                sequences.append(ids)
            
            print(f"✅ Tokenized {p.name} (variants={len(variants)})")
        except Exception as e:
            print(f"❌ Failed to tokenize {p.name}: {e}")

    if len(sequences) == 0:
        raise SystemExit("No valid token sequences produced from MIDI_examples")

    try:
        np.savez_compressed(cache_npz, seqs=np.array(sequences, dtype=object))
        print(f"💾 Cached tokens -> {cache_npz}")
    except Exception:
        pass
    return sequences


# ─── DATASET ────────────────────────────────────────────────────────────────────
class LMTokenDataset(Dataset):
    def __init__(self, sequences: List[List[int]], block_size: int):
        self.block_size = int(block_size)
        self.samples: List[List[int]] = []
        for seq in sequences:
            if len(seq) < 2:
                continue
            # slide window
            for i in range(0, max(1, len(seq) - self.block_size), self.block_size):
                window = seq[i : i + self.block_size + 1]
                if len(window) >= 2:
                    self.samples.append(window)
        if len(self.samples) == 0:
            # Fallback: center-crop each seq
            for seq in sequences:
                cut = seq[: self.block_size + 1]
                if len(cut) >= 2:
                    self.samples.append(cut)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        input_ids = torch.tensor(item[:-1], dtype=torch.long)
        labels = torch.tensor(item[1:], dtype=torch.long)
        return {"input_ids": input_ids, "labels": labels}


# ─── TRAIN ──────────────────────────────────────────────────────────────────────
def train_model():
    # Lazy import transformers after disabling TF; avoid Trainer to bypass TF/Keras
    global GPT2Config, GPT2LMHeadModel
    try:
        from transformers import (
            GPT2Config,
            GPT2LMHeadModel,
        )
    except Exception as e:
        raise SystemExit(f"Transformers import failed: {e}\nTry: pip install -r Music/Midi_magenta/requirements.txt")
    require([(torch, "torch")])
    # Force tokenizer to the one used for training
    tokenizer = load_training_tokenizer()
    midi_files = list_midis(MIDI_DIR)
    if not midi_files:
        raise SystemExit(f"No MIDI files found in {MIDI_DIR}")

    sequences = tokenize_corpus(tokenizer, midi_files, CACHE_DIR / "tokens_remi.npz")

    # Build datasets
    block_size = int(os.getenv("MUSICML_BLOCK", "512"))
    random.shuffle(sequences)
    split = max(1, int(0.9 * len(sequences)))
    train_ds = LMTokenDataset(sequences[:split], block_size)
    eval_ds = LMTokenDataset(sequences[split:], block_size)

    # Model config sized for small corpora
    vocab_size = getattr(tokenizer, 'vocab_size', None) or (len(getattr(tokenizer, 'vocab', {})) or 5000)
    n_layer = int(os.getenv("MUSICML_LAYERS", "6"))
    n_head = int(os.getenv("MUSICML_HEADS", "8"))
    n_embd = int(os.getenv("MUSICML_DIM", "256"))
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=block_size,
        n_ctx=block_size,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=None,
        eos_token_id=None,
    )
    model = GPT2LMHeadModel(config)

    # Manual training loop (no transformers.Trainer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    from torch.utils.data import DataLoader
    batch_size = int(os.getenv("MUSICML_BATCH", "2"))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False) if len(eval_ds) > 0 else None

    lr = float(os.getenv("MUSICML_LR", "5e-4"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    epochs = int(os.getenv("MUSICML_EPOCHS", "2"))
    print("🚀 Training model (manual loop)...")
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"Epoch {epoch} Step {step} - loss {running/50.0:.4f}")
                running = 0.0

        if eval_loader is not None:
            model.eval()
            eval_loss = 0.0
            eval_steps = 0
            with torch.no_grad():
                for batch in eval_loader:
                    input_ids = batch["input_ids"].to(device)
                    labels = batch["labels"].to(device)
                    outputs = model(input_ids=input_ids, labels=labels)
                    eval_loss += outputs.loss.item()
                    eval_steps += 1
            if eval_steps > 0:
                print(f"Epoch {epoch} - eval loss {eval_loss/eval_steps:.4f}")

    save_dir = MODEL_DIR / "gpt2_remi"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    try:
        with open(save_dir / "tokenizer_path.txt", "w") as f:
            f.write(str(TOKENIZER_JSON))
    except Exception:
        pass
    print("✅ Training complete and model saved.")


# ─── GENERATION ─────────────────────────────────────────────────────────────────
def sample_model(max_new_tokens: int = 2048, temperature: float = 1.0, top_p: float = 0.95, top_k: int = 0):
    require([(torch, "torch")])
    # Lazy import for generation too
    global GPT2LMHeadModel
    if GPT2LMHeadModel is None:
        try:
            from transformers import GPT2LMHeadModel as _GPT2LMHeadModel
            GPT2LMHeadModel = _GPT2LMHeadModel
        except Exception as e:
            raise SystemExit(f"Transformers import failed: {e}")
    tokenizer = load_training_tokenizer()

    model_path = MODEL_DIR / "gpt2_remi"
    if not model_path.exists():
        raise SystemExit("Model not found. Train first: python3 Music/Midi_magenta/MusicML.py train")
    model = GPT2LMHeadModel.from_pretrained(str(model_path))
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Optional prime seed from specific MIDI (env: MUSICML_SEED_SOURCE / MUSICML_SEED_TOKENS)
    cache_npz = CACHE_DIR / "tokens_remi.npz"
    seed_source = os.getenv("MUSICML_SEED_SOURCE")
    seed_tokens_target = int(os.getenv("MUSICML_SEED_TOKENS", "128"))
    seed_seq: List[int] = []
    if seed_source:
        try:
            from symusic.core import ScoreTick as _Score
            with open(seed_source, 'rb') as fh:
                data_b = fh.read()
            score = _Score.from_midi(data_b, False)
            tok = tokenizer(score)
            if isinstance(tok, list):
                for t in tok:
                    seed_seq.extend(list(getattr(t, 'ids', [])))
            else:
                seed_seq = list(getattr(tok, 'ids', []))
        except Exception:
            try:
                midi_src = MidiFile(seed_source)
                tok = tokenizer(midi_src)
                if isinstance(tok, list):
                    for t in tok:
                        seed_seq.extend(list(getattr(t, 'ids', [])))
                else:
                    seed_seq = list(getattr(tok, 'ids', []))
            except Exception:
                seed_seq = []
    if not seed_seq:
        if cache_npz.exists() and np is not None:
            data = np.load(cache_npz, allow_pickle=True)
            seqs = data["seqs"].tolist()
            seed_seq = list(random.choice(seqs))
        else:
            seed_seq = [0]
    # Flatten to ints
    flat_seed = []
    for x in seed_seq[:min(seed_tokens_target, 256)]:
        try:
            flat_seed.append(int(x))
        except Exception:
            continue
    seed_seq = flat_seed or [0]

    # Iterative generation to respect context window and avoid position embedding overflow
    rep_penalty = float(os.getenv("MUSICML_REP", "1.2"))
    no_repeat_ngram_size = int(os.getenv("MUSICML_NO_REPEAT_N", "4"))
    total_new = int(os.getenv("MUSICML_TOTAL_NEW", str(max_new_tokens)))
    step = int(os.getenv("MUSICML_STEP", "128"))
    ctx = int(getattr(model.config, 'n_positions', 512))

    # Build reverse vocab to detect Pitch token density (best-effort)
    id_to_token: Optional[List[str]] = None
    try:
        vocab_obj = getattr(tokenizer, 'vocab', None)
        if isinstance(vocab_obj, dict):
            id_to_token = [""] * (max(vocab_obj.values()) + 1)
            for tok_str, tok_id in vocab_obj.items():
                if 0 <= tok_id < len(id_to_token):
                    id_to_token[tok_id] = str(tok_str)
        elif isinstance(vocab_obj, list):
            id_to_token = [str(x) for x in vocab_obj]
    except Exception:
        id_to_token = None

    def count_pitch_tokens(ids: List[int]) -> int:
        if not id_to_token:
            return 0
        c = 0
        for i in ids:
            if 0 <= int(i) < len(id_to_token):
                s = id_to_token[int(i)]
                if s.startswith("Pitch_") or s.startswith("NoteOn_"):
                    c += 1
        return c

    def repair_remi_sequence(ids: List[int]) -> List[int]:
        if not id_to_token:
            return ids
        token_to_id = {}
        for idx, s in enumerate(id_to_token):
            if s:
                token_to_id[s] = idx

        def find_token_id_exact(name: str) -> Optional[int]:
            return token_to_id.get(name)

        def find_token_id_prefix(prefix: str) -> Optional[int]:
            for idx, s in enumerate(id_to_token):
                if s.startswith(prefix):
                    return idx
            return None

        repaired: List[int] = []
        in_bar = False
        have_position = False
        expect = "pitch"  # pitch -> velocity -> duration

        # Ensure starting Bar and Position_0
        bar_id = find_token_id_exact("Bar") or find_token_id_prefix("Bar")
        pos0_id = find_token_id_exact("Position_0") or find_token_id_prefix("Position_0")
        if bar_id is not None:
            repaired.append(bar_id)
            in_bar = True
        if pos0_id is not None:
            repaired.append(pos0_id)
            have_position = True

        for tid in ids:
            s = id_to_token[int(tid)] if 0 <= int(tid) < len(id_to_token) else ""
            if not s:
                continue
            if s.startswith("Bar"):
                # Start new bar
                if bar_id is not None:
                    repaired.append(bar_id)
                in_bar = True
                have_position = False
                expect = "pitch"
                # Add Position_0 at bar start
                if pos0_id is not None:
                    repaired.append(pos0_id)
                    have_position = True
                continue
            if s.startswith("Position_"):
                if in_bar:
                    repaired.append(int(tid))
                    have_position = True
                    expect = "pitch"
                continue
            if s.startswith("Pitch_") or s.startswith("NoteOn_"):
                if in_bar and have_position and expect == "pitch":
                    repaired.append(int(tid))
                    expect = "velocity"
                continue
            if s.startswith("Velocity_"):
                if expect == "velocity":
                    repaired.append(int(tid))
                    expect = "duration"
                continue
            if s.startswith("Duration_"):
                if expect == "duration":
                    repaired.append(int(tid))
                    expect = "pitch"
                continue
            # Allow some globals
            if s.startswith("Tempo_") or s.startswith("TimeSig_") or s.startswith("Program_"):
                repaired.append(int(tid))
                continue
            # Other tokens are dropped
        return repaired if len(repaired) > 0 else ids

    gen_ids = list(seed_seq)

    # Manual top-p sampler for fallback
    def _sample_top_p(logits, p=0.9, temp=1.0):
        logits = logits / max(1e-6, float(temp))
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = cumsum > p
        mask[..., 0] = False
        sorted_probs[mask] = 0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(sorted_probs, num_samples=1)
        token = sorted_idx.gather(-1, idx)
        return int(token.item())
    with torch.no_grad():
        while len(gen_ids) < len(seed_seq) + total_new:
            context = gen_ids[-(ctx - 1):] if len(gen_ids) >= (ctx - 1) else gen_ids
            input_ids = torch.tensor([context], dtype=torch.long, device=device)
            max_allow = max(1, ctx - len(context))
            need = min(step, max_allow, len(seed_seq) + total_new - len(gen_ids))
            try:
                out = model.generate(
                    input_ids,
                    max_new_tokens=need,
                    do_sample=True,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k) if int(top_k) > 0 else 0,
                    repetition_penalty=rep_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    pad_token_id=0,
                )
                seq = out[0].tolist()
                new_tokens = seq[len(context):]
            except Exception:
                # Fallback: manual step-by-step sampling for this chunk
                new_tokens = []
                last_ids = [int(y) for y in context[:] if isinstance(y, (int, float))]
                for _ in range(need):
                    safe_ctx = [int(y) for y in last_ids[-(ctx-1):]] or [0]
                    ids = torch.tensor([safe_ctx], dtype=torch.long, device=device)
                    outputs = model(ids)
                    logits = outputs.logits[0, -1, :].detach().clone()
                    # simple repetition penalty
                    for t in set(int(t) for t in last_ids[-256:] if isinstance(t, (int, float))):
                        it = int(t)
                        if 0 <= it < logits.shape[-1]:
                            logits[it] /= rep_penalty
                    ntok = _sample_top_p(logits, p=float(top_p), temp=float(temperature))
                    new_tokens.append(ntok)
                    last_ids.append(ntok)
            if not new_tokens:
                break
            # Density guard: ensure some pitch tokens in this chunk; if not, resample once hotter
            min_pitch = int(os.getenv("MUSICML_MIN_PITCHES_PER_CHUNK", "3"))
            if count_pitch_tokens(new_tokens) < min_pitch and need >= 8:
                # Try a manual resample with slightly hotter temp
                new_tokens2 = []
                last_ids = [int(y) for y in context[:] if isinstance(y, (int, float))]
                for _ in range(need):
                    safe_ctx = [int(y) for y in last_ids[-(ctx-1):]] or [0]
                    ids = torch.tensor([safe_ctx], dtype=torch.long, device=device)
                    outputs = model(ids)
                    logits = outputs.logits[0, -1, :].detach().clone()
                    for t in set(int(t) for t in last_ids[-256:] if isinstance(t, (int, float))):
                        it = int(t)
                        if 0 <= it < logits.shape[-1]:
                            logits[it] /= max(1.0, rep_penalty - 0.05)
                    ntok = _sample_top_p(logits, p=float(top_p), temp=float(temperature) * 1.1)
                    new_tokens2.append(ntok)
                    last_ids.append(ntok)
                new_tokens = new_tokens2
            gen_ids.extend(new_tokens)
            # Optional anneal temperature slightly per chunk
            temperature = max(0.9, float(temperature) * 0.995)
    # Decode to MIDI (with a repair attempt)
    try:
        tokens_single_track = [gen_ids]
        try:
            decoded = tokenizer.decode(tokens_single_track)
        except Exception:
            fixed = repair_remi_sequence(gen_ids)
            decoded = tokenizer.decode([fixed])
    except Exception as e:
        raise SystemExit(f"Decoding failed: {e}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUTPUT_DIR / f"generated_tmp_{int(time.time())}.mid"
    final_path = OUTPUT_DIR / f"generated_{int(time.time())}.mid"
    # Write decoded first to temp
    if hasattr(decoded, "dump_midi"):
        decoded.dump_midi(str(tmp_path))
    elif hasattr(decoded, "write_midi"):
        decoded.write_midi(str(tmp_path))
    elif hasattr(decoded, "dump"):
        decoded.dump(str(tmp_path))
    else:
        raise SystemExit("Unknown decoded object type; cannot write MIDI")

    # Optional rule-based postprocessing
    def _apply_rules(input_mid_path: str, output_mid_path: str):
        try:
            midi = MidiFile(input_mid_path)
        except Exception:
            # If load fails, just move tmp to final
            import shutil as _sh
            _sh.move(input_mid_path, output_mid_path)
            return

        rules_on = os.getenv("MUSICML_RULES_ENABLED", "1") == "1"
        if not rules_on:
            midi.dump(output_mid_path)
            return

        # Pitch range clamp via octaves
        pr_enabled = os.getenv("MUSICML_RULES_PITCH_RANGE", "1") == "1"
        pitch_min = int(os.getenv("MUSICML_PITCH_MIN", "21"))
        pitch_max = int(os.getenv("MUSICML_PITCH_MAX", "108"))

        # Leap resolution
        leap_enabled = os.getenv("MUSICML_RULES_ENFORCE_LEAP", "1") == "1"
        max_leap = int(os.getenv("MUSICML_RULES_MAX_LEAP", "24"))

        # Silence limiting (IOI)
        silence_enabled = os.getenv("MUSICML_RULES_LIMIT_SILENCE", "0") == "1"
        max_ioi = int(os.getenv("MUSICML_RULES_MAX_IOI_TICKS", "960"))  # 2 beats at tpq=480

        for inst in midi.instruments:
            notes = sorted(inst.notes, key=lambda x: (x.start, x.pitch))
            if not notes:
                continue
            # Pitch range clamp initial
            if pr_enabled:
                for n in notes:
                    p = int(n.pitch)
                    while p < pitch_min:
                        p += 12
                    while p > pitch_max:
                        p -= 12
                    n.pitch = int(max(pitch_min, min(pitch_max, p)))
            # Enforce leap with octave wrapping toward previous
            if leap_enabled and len(notes) > 1:
                prev_p = int(notes[0].pitch)
                for i in range(1, len(notes)):
                    p = int(notes[i].pitch)
                    # move by octaves to minimize distance
                    best = p
                    while abs(best - prev_p) > max_leap and best >= pitch_min - 12:
                        if best > prev_p:
                            best -= 12
                        else:
                            best += 12
                    # final clamp
                    while best < pitch_min:
                        best += 12
                    while best > pitch_max:
                        best -= 12
                    notes[i].pitch = int(max(pitch_min, min(pitch_max, best)))
                    prev_p = int(notes[i].pitch)

            # Limit long IOIs by pulling forward slightly (naive)
            if silence_enabled and len(notes) > 1:
                for i in range(len(notes) - 1):
                    cur = notes[i]
                    nxt = notes[i + 1]
                    gap = nxt.start - cur.start
                    if gap > max_ioi:
                        shift = gap - max_ioi
                        nxt.start = max(cur.start + 1, nxt.start - shift)
                        if nxt.end <= nxt.start:
                            nxt.end = nxt.start + 1

            inst.notes = sorted(notes, key=lambda x: (x.start, x.pitch))

        midi.dump(output_mid_path)

    _apply_rules(str(tmp_path), str(final_path))
    try:
        os.remove(tmp_path)
    except Exception:
        pass
    print(f"🎵 Wrote generated MIDI -> {final_path}")


# ─── RETROGRADE (optional, non-ML) ──────────────────────────────────────────────
def retrograde_from_midi(source_path: Optional[str] = None):
    require([(MidiFile, "miditoolkit")])
    # Pick a source MIDI if not provided
    if not source_path:
        midis = list_midis(MIDI_DIR)
        if not midis:
            raise SystemExit(f"No MIDI files in {MIDI_DIR}")
        source_path = str(random.choice(midis))

    midi = MidiFile(source_path)
    # Compute global start/end
    min_start = None
    max_end = None
    for inst in midi.instruments:
        for n in inst.notes:
            min_start = n.start if min_start is None else min(min_start, n.start)
            max_end = n.end if max_end is None else max(max_end, n.end)
    if min_start is None or max_end is None:
        raise SystemExit("Source MIDI has no notes")

    total_len = max_end - min_start
    # Build retrograde notes by mirroring around (min_start + max_end)
    for inst in midi.instruments:
        for n in inst.notes:
            dur = n.end - n.start
            # Distance from start normalized: d = n.start - min_start
            d = n.start - min_start
            new_start = min_start + (total_len - d - dur)
            n.start = int(max(0, new_start))
            n.end = int(max(n.start + 1, n.start + dur))
        # Ensure ordering
        inst.notes.sort(key=lambda x: (x.start, x.pitch))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"retrograde_{int(time.time())}.mid"
    midi.dump(str(out_path))
    print(f"🎵 Wrote retrograde MIDI -> {out_path}")


def retrograde_rhythm_from_midi(source_path: Optional[str] = None):
    require([(MidiFile, "miditoolkit")])
    # Choose source
    if not source_path:
        midis = list_midis(MIDI_DIR)
        if not midis:
            raise SystemExit(f"No MIDI files in {MIDI_DIR}")
        source_path = str(random.choice(midis))

    midi = MidiFile(source_path)
    # For each instrument: keep pitch order, reverse rhythmic pattern (IOIs and durations)
    for inst in midi.instruments:
        if not inst.notes or len(inst.notes) < 2:
            continue
        notes = sorted(inst.notes, key=lambda x: (x.start, x.pitch))
        min_start = notes[0].start
        # Collect sequences
        onsets = [n.start for n in notes]
        durations = [n.end - n.start for n in notes]
        iois = [onsets[i+1] - onsets[i] for i in range(len(onsets)-1)]
        if len(iois) == 0:
            continue
        iois_rev = list(reversed(iois))
        durations_rev = list(reversed(durations))

        # Build new onset times from reversed IOIs anchored at min_start
        new_onsets_rel = [0]
        for d in iois_rev:
            new_onsets_rel.append(new_onsets_rel[-1] + int(d))
        new_onsets = [int(min_start + r) for r in new_onsets_rel]

        # Apply to notes in original pitch order
        for i, n in enumerate(notes):
            new_start = max(0, new_onsets[i])
            new_dur = max(1, int(durations_rev[i]))
            n.start = new_start
            n.end = new_start + new_dur
        # Ensure ordering
        inst.notes = sorted(notes, key=lambda x: (x.start, x.pitch))

    # Write out
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"retro_rhythm_{int(time.time())}.mid"
    midi.dump(str(out_path))
    print(f"🎵 Wrote retrograde rhythm MIDI -> {out_path}")


def invert_intervals_from_midi(source_path: Optional[str] = None):
    require([(MidiFile, "miditoolkit")])
    # Choose source
    if not source_path:
        midis = list_midis(MIDI_DIR)
        if not midis:
            raise SystemExit(f"No MIDI files in {MIDI_DIR}")
        source_path = str(random.choice(midis))

    midi = MidiFile(source_path)

    def invert_delta(delta: int) -> int:
        if delta == 0:
            return 0
        a = abs(delta) % 12
        inv_a = 0 if a == 0 else 12 - a
        return -inv_a if delta > 0 else inv_a

    for inst in midi.instruments:
        if not inst.notes or len(inst.notes) < 2:
            continue
        notes = sorted(inst.notes, key=lambda x: (x.start, x.pitch))
        # Keep first pitch as anchor
        base_pitch = notes[0].pitch
        new_pitches = [base_pitch]
        # Build inverted deltas
        for i in range(1, len(notes)):
            d = int(notes[i].pitch) - int(notes[i-1].pitch)
            d_inv = invert_delta(d)
            new_pitches.append(new_pitches[-1] + d_inv)
        # Clamp to MIDI range with octave shifts
        for i, n in enumerate(notes):
            p = new_pitches[i]
            while p < 0:
                p += 12
            while p > 127:
                p -= 12
            n.pitch = int(p)
        inst.notes = sorted(notes, key=lambda x: (x.start, x.pitch))

    # Write out
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"invert_intervals_{int(time.time())}.mid"
    midi.dump(str(out_path))
    print(f"🎵 Wrote inverted-intervals MIDI -> {out_path}")


# ─── MAIN ───────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Usage: python3 Music/Midi_magenta/MusicML.py [train|sample|retro|retro_rhythm|invert_intervals]")
        sys.exit(1)

    cmd = sys.argv[1].lower()
    if cmd == "train":
        train_model()
    elif cmd == "sample":
        # Optional CLI overrides
        max_new = int(os.getenv("MUSICML_MAX_NEW", "2048"))
        temperature = float(os.getenv("MUSICML_TEMP", "1.0"))
        top_p = float(os.getenv("MUSICML_TOP_P", "0.95"))
        top_k = int(os.getenv("MUSICML_TOP_K", "0"))
        sample_model(max_new_tokens=max_new, temperature=temperature, top_p=top_p, top_k=top_k)
    elif cmd == "retro":
        # Optional source path via env MUSICML_SOURCE
        source = os.getenv("MUSICML_SOURCE")
        retrograde_from_midi(source)
    elif cmd == "retro_rhythm":
        source = os.getenv("MUSICML_SOURCE")
        retrograde_rhythm_from_midi(source)
    elif cmd == "invert_intervals":
        source = os.getenv("MUSICML_SOURCE")
        invert_intervals_from_midi(source)
    else:
        print("Unknown command. Use: train | sample | retro | retro_rhythm | invert_intervals")
        sys.exit(1)


if __name__ == "__main__":
    main()


