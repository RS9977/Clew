"""Frozen Qwen hidden states that feed the two trained adapter heads.
load_qwen_for_hidden_states, extract_hidden_states_one_func, process_one_translation_unit: per-function hidden states.
program_cache: all TUs of one program, keeping the top max_chunks_per_prog chunks by token count.
Defaults used by Clew: k_t=7, min_func_size=2, max_tokens=256, max_chunks_per_prog=8.

Which functions feed the adapters: in each translation unit, the functions with at least min_func_size IR
instructions are ranked by approximate IR instruction count (text lines, see
function_sizes in ir.py) and the largest max_chunks_per_prog (8) are kept, each truncated to
max_tokens (256) tokens.  If the translation units of a program give more than 8 functions together, the 8 with the
most tokens after truncation are kept (functions that reach the 256-token cap tie).  For a program with one
translation unit, only the IR instruction count decides."""
from __future__ import annotations

import shutil

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from clew.encoder.ir import emit_ir, function_sizes, split_functions, scratch_dir


def _warn(msg):
    print(f"[clew] WARNING: {msg}", flush=True)


def load_qwen_for_hidden_states(
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B",
    device: str = "cuda:0",
    dtype=torch.float16,
) -> tuple[AutoTokenizer, AutoModel, int, int]:
    """Load frozen Qwen model with output_hidden_states=True capability."""
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=dtype,
        output_hidden_states=True,
    ).to(device)
    model.eval()
    hidden_dim = model.config.hidden_size
    n_layers = model.config.num_hidden_layers

    return tok, model, hidden_dim, n_layers


def extract_hidden_states_one_func(
    func_text: str,
    tok: AutoTokenizer,
    model: AutoModel,
    device: str,
    max_tokens: int,
    split_layer_idx: int,
) -> dict | None:
    """Extract frozen hidden states for one function IR text.

    Returns:
        {
            "hidden_at_start": [T, 1536] fp16 numpy,
            "hidden_at_split": [T, 1536] fp16 numpy,
            "token_mask": [T] bool,
        }
        where T is the number of tokens after truncation, at most max_tokens.
        Returns None if tokenization fails.
    """
    try:
        enc = tok(
            func_text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_tokens,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
    except Exception as e:
        _warn(f"tokenization failed ({type(e).__name__}: {e})")
        return None

    with torch.no_grad():
        out = model(**enc)
        # out.hidden_states is a tuple of (n_layers + 1) tensors
        # hidden_states[0] is the embedding output, hidden_states[i+1] the output of decoder layer i; each is [B, T, D]
        all_hidden = out.hidden_states

    # Extract layers: all_hidden[0] is embedding (hidden_at_start), all_hidden[1] is layer 0, etc.
    # So layer L is in all_hidden[L+1]
    hidden_at_start = all_hidden[0]  # [1, T, D] - embedding layer output
    split_hidden = all_hidden[split_layer_idx + 1]  # [1, T, D]

    # Convert to numpy, float16 for memory efficiency
    hidden_at_start_np = hidden_at_start.squeeze(0).cpu().float().numpy().astype(np.float16)
    hidden_at_split_np = split_hidden.squeeze(0).cpu().float().numpy().astype(np.float16)

    token_mask_np = enc["attention_mask"].squeeze(0).cpu().numpy().astype(bool)

    return {
        "hidden_at_start": hidden_at_start_np,
        "hidden_at_split": hidden_at_split_np,
        "token_mask": token_mask_np,
    }


def process_one_translation_unit(
    src: str,
    tu: dict,
    tok: AutoTokenizer,
    model: AutoModel,
    device: str,
    max_tokens: int,
    split_layer_idx: int,
    hidden_dim: int,
    max_chunks_per_prog: int,
    min_func_size: int,
) -> tuple[dict, int] | None:
    """Process one translation unit: emit IR, extract functions, extract hidden states.

    Returns:
        (save_dict, n_chunks_valid) or None if processing failed.
    """
    wd = scratch_dir("clew_adapters")
    try:
        ll = wd / "m.ll"
        if not emit_ir(tu, ll):
            _warn(f"clang could not emit IR for {src}; it is left out of the adapter input")
            return None

        # Get function sizes and split
        sizes = function_sizes(ll)
        funcs = split_functions(ll)
        if not funcs:
            print(f"[clew] note: no function definition found in the IR of {src}; it adds nothing to the adapter "
                  f"input", flush=True)
            return None

        # Filter by min_func_size and sort by size (largest first)
        funcs_filt = {
            name: text for name, text in funcs.items()
            if sizes.get(name, 0.0) >= min_func_size
        }
        funcs_sorted = sorted(
            funcs_filt.items(), key=lambda kv: -sizes.get(kv[0], 0.0)
        )
        funcs_sorted = funcs_sorted[:max_chunks_per_prog]

        if not funcs_sorted:
            return None

        # Extract hidden states for each function
        chunk_hidden_at_start = []
        chunk_hidden_at_split = []
        chunk_token_masks = []
        n_chunks_valid = 0

        for func_name, func_text in funcs_sorted:
            result = extract_hidden_states_one_func(
                func_text, tok, model, device, max_tokens,
                split_layer_idx
            )
            if result is None:
                _warn(f"function {func_name} of {src} is left out of the adapter input")
                continue

            chunk_hidden_at_start.append(result["hidden_at_start"])
            chunk_hidden_at_split.append(result["hidden_at_split"])
            chunk_token_masks.append(result["token_mask"])
            n_chunks_valid += 1

        if n_chunks_valid == 0:
            return None

        # Pad to max_tokens
        padded_hidden_at_start = np.zeros(
            (n_chunks_valid, max_tokens, hidden_dim), dtype=np.float16
        )
        padded_hidden_at_split = np.zeros(
            (n_chunks_valid, max_tokens, hidden_dim), dtype=np.float16
        )
        padded_token_masks = np.zeros(
            (n_chunks_valid, max_tokens), dtype=bool
        )

        for chunk_idx, (h_start, h_split, masks) in enumerate(
            zip(chunk_hidden_at_start, chunk_hidden_at_split, chunk_token_masks)
        ):
            n_t = len(masks)
            padded_hidden_at_start[chunk_idx, :n_t] = h_start[:n_t]
            padded_hidden_at_split[chunk_idx, :n_t] = h_split[:n_t]
            padded_token_masks[chunk_idx, :n_t] = masks[:n_t]

        # Build save dict
        save_dict = {
            "hidden_at_start": padded_hidden_at_start,
            "hidden_at_split": padded_hidden_at_split,
            "token_mask": padded_token_masks,
            "n_chunks": np.array(n_chunks_valid, dtype=np.int64),
        }

        return (save_dict, n_chunks_valid)

    except Exception as e:
        _warn(f"{src} is left out of the adapter input ({type(e).__name__}: {e})")
        return None
    finally:
        shutil.rmtree(wd, ignore_errors=True)


def program_cache(tus, tok, model, device, max_tokens=256, k_t=7, min_func_size=2, max_chunks_per_prog=8):
    """One program (list of TU dicts {src, extra, cwd}) -> dict(hidden_at_start, hidden_at_split, token_mask, n_chunks,
    n_translation_units, n_translation_units_requested) or None.  n_translation_units counts the TUs that gave at least
    one function with min_func_size or more IR instructions (before the top-max_chunks_per_prog selection); a TU whose
    IR could not be emitted, or a function that could not be tokenized, is reported with a warning."""
    hidden_dim = model.config.hidden_size; n_layers = model.config.num_hidden_layers
    split_layer_idx = n_layers - k_t
    chunk_hidden_at_start_all = []
    chunk_hidden_at_split_all = []
    chunk_token_masks_all = []
    n_chunks_valid_all = 0
    n_tus_used = 0
    for tu in tus:
        result = process_one_translation_unit(
            tu["src"], tu, tok, model, device, max_tokens,
            split_layer_idx, hidden_dim,
            max_chunks_per_prog, min_func_size
        )
        if result is None:
            continue
        save_dict, n_chunks_valid = result
        n_tus_used += 1
        chunk_hidden_at_start_all.append(save_dict["hidden_at_start"])
        chunk_hidden_at_split_all.append(save_dict["hidden_at_split"])
        chunk_token_masks_all.append(save_dict["token_mask"])
        n_chunks_valid_all += n_chunks_valid
    if n_chunks_valid_all == 0:
        return None
    benchmark_hidden_at_start = np.vstack(chunk_hidden_at_start_all)
    benchmark_hidden_at_split = np.vstack(chunk_hidden_at_split_all)
    benchmark_token_masks = np.vstack(chunk_token_masks_all)
    if n_chunks_valid_all > max_chunks_per_prog:
        # Keep largest chunks by token count
        token_counts = benchmark_token_masks.sum(axis=1)
        top_indices = np.argsort(-token_counts)[:max_chunks_per_prog]
        benchmark_hidden_at_start = benchmark_hidden_at_start[top_indices]
        benchmark_hidden_at_split = benchmark_hidden_at_split[top_indices]
        benchmark_token_masks = benchmark_token_masks[top_indices]
        n_chunks_valid_all = max_chunks_per_prog
    return {
        "hidden_at_start": benchmark_hidden_at_start,
        "hidden_at_split": benchmark_hidden_at_split,
        "token_mask": benchmark_token_masks,
        "n_chunks": np.array(n_chunks_valid_all, dtype=np.int64),
        "n_translation_units": n_tus_used,
        "n_translation_units_requested": len(tus),
    }
