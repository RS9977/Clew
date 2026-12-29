"""Frozen part of the program embedding (first 1536 entries): frozen Qwen2.5-Coder-1.5B, mean-pooled per function,
averaged over functions.
Settings: max_tokens=4096, batch 8, min_func_size=2, all TUs of a program pooled together.
load_qwen takes a dtype argument: float16 on CUDA; float16 on CPU is very slow, so predict.py uses float32 on CPU."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from clew.encoder.ir import emit_ir, function_sizes, split_functions, scratch_dir


def load_qwen(model_name: str = "Qwen/Qwen2.5-Coder-1.5B",
              device: str = "cuda:0", dtype=torch.float16) -> tuple[AutoTokenizer, AutoModel, int]:
    """Load frozen AutoTokenizer + AutoModel (torch_dtype=dtype), .eval().

    Returns:
        (tokenizer, model, hidden_dim)
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    hidden_dim = model.config.hidden_size

    return tok, model, hidden_dim


def embed_chunks(chunks: list[str], tok: AutoTokenizer, model: AutoModel,
                 device: str, max_tokens: int = 4096,
                 batch_size: int = 8) -> np.ndarray:
    """Batched frozen forward pass.

    For each chunk (one function's IR text), tokenize with truncation=True,
    max_length=max_tokens (this truncates only WITHIN one function for pathologically huge
    functions -- never across functions). Pool per-chunk in fp32 with an
    attention-mask-weighted mean over the real (non-pad) tokens.

    Args:
        chunks: List of IR text strings (one per function).
        tok: AutoTokenizer for Qwen.
        model: AutoModel (already on device, eval mode).
        device: Device string for model ("cuda:0", etc.).
        max_tokens: Max tokens per function (default 4096).
        batch_size: Batch size for forward passes (default 8).

    Returns:
        np.ndarray of shape [n_chunks, hidden_dim] in float32.
    """
    if not chunks:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)

    all_embeddings: list[np.ndarray] = []

    # Process in batches
    for batch_start in range(0, len(chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(chunks))
        batch_texts = chunks[batch_start:batch_end]

        # Tokenize with truncation (within-function only)
        enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_tokens)
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            # Pool in fp32. Summing many fp16 hidden states overflows the fp16 range.
            h = model(**enc).last_hidden_state.float()

            # Check for non-finite values (overflow)
            if not torch.isfinite(h).all():
                n_bad = int((~torch.isfinite(h)).any(dim=(1, 2)).sum())
                print(f"[clew-encoder] WARNING: {n_bad}/{len(batch_texts)} texts in this batch "
                      f"produced non-finite hidden states; "
                      f"try --qwen-dtype float32.")

        # Attention-mask-weighted mean over real (non-pad) tokens
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        # Mean over real tokens only; padding would drag every vector toward the pad
        # embedding and make short programs look alike
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)  # [batch_size, hidden_dim]

        # Convert to float32 numpy and append
        batch_embs = pooled.float().cpu().numpy()
        all_embeddings.append(batch_embs)

    # Concatenate all batches
    return np.vstack(all_embeddings).astype(np.float32)


def program_chunk_embeddings(tus: list[dict], tok: AutoTokenizer,
                              model: AutoModel, device: str,
                              max_tokens: int = 4096,
                              min_func_size: int = 2) -> dict | None:
    """Embed all functions from all TUs of ONE program.

    tus: List of TU dicts ({"src","extra","cwd"}) belonging to ONE program (a single TU for
        the training programs, or multiple sources for a multi-file benchmark).

    For each TU: emit_ir (compile to a temp .ll), split_functions(), drop functions under
    min_func_size instructions (function_sizes: an approximate count from text lines),
    embed the rest.

    Returns:
        {
            "chunk_embs": np.ndarray [n_chunks, hidden_dim] (all functions across all TUs),
            "n_functions": int (number of embedded functions),
            "n_translation_units": int (translation units whose IR was emitted),
            "n_translation_units_requested": int (translation units passed in),
            "tokens_processed": int (sum of real token counts actually embedded, i.e.
                                      min(true_len, max_tokens) summed over chunks),
            "tokens_total": int (sum of TRUE untruncated token counts, for computing coverage),
            "fraction_of_program_covered": tokens_processed / max(tokens_total, 1),
            "n_chunks": int (number of function chunks embedded),
            "sizes": np.ndarray [n_chunks] float32 (approximate instruction count per chunk),
        }

        If a whole program ends up with n_chunks == 0, return None (caller must skip).
    """
    wd = scratch_dir("clew_enc")

    try:
        all_chunks: list[str] = []
        all_true_token_counts: list[int] = []
        all_real_token_counts: list[int] = []
        all_sizes: list[float] = []
        n_functions = 0
        successful_tus = 0

        for tu_idx, tu in enumerate(tus):
            # short per-TU file name (a flattened absolute source path can exceed the file-name length limit)
            ll = wd / f"m_{tu_idx}.ll"

            # Emit IR
            if not emit_ir(tu, ll):
                print(f"[clew] WARNING: clang could not emit IR for {tu['src']}; it is left out of the embedding",
                      flush=True)
                continue

            successful_tus += 1

            # Get function sizes for filtering
            sizes = function_sizes(ll)

            # Split functions
            funcs = split_functions(ll)
            if not funcs:
                print(f"[clew] note: no function definition found in the IR of {tu['src']}; it adds nothing to the "
                      f"embedding", flush=True)
                continue

            # Filter by minimum function size and collect chunks
            for func_name, func_ir in funcs.items():
                func_size = sizes.get(func_name, 0.0)

                # Skip tiny functions (declarations/trivial wrappers)
                if func_size < min_func_size:
                    continue

                all_chunks.append(func_ir)
                all_sizes.append(func_size)
                n_functions += 1

                # Token counts: true (untruncated) and real (after truncation)
                true_tokens = len(tok.encode(func_ir))
                real_tokens = min(true_tokens, max_tokens)

                all_true_token_counts.append(true_tokens)
                all_real_token_counts.append(real_tokens)

        # If no functions passed filtering, return None
        if not all_chunks:
            return None

        # Embed all chunks
        chunk_embs = embed_chunks(all_chunks, tok, model, device, max_tokens=max_tokens)

        tokens_processed = sum(all_real_token_counts)
        tokens_total = sum(all_true_token_counts)
        fraction_covered = tokens_processed / max(tokens_total, 1)

        return {
            "chunk_embs": chunk_embs,
            "n_functions": n_functions,
            "n_translation_units": successful_tus,
            "n_translation_units_requested": len(tus),
            "tokens_processed": tokens_processed,
            "tokens_total": tokens_total,
            "fraction_of_program_covered": fraction_covered,
            "n_chunks": len(all_chunks),
            "sizes": np.array(all_sizes, dtype=np.float32),
        }

    except Exception as e:
        print(f"[clew] ERROR while encoding the program: {type(e).__name__}: {e}", flush=True)
        return None

    finally:
        import shutil
        shutil.rmtree(wd, ignore_errors=True)


def mean_pool_program(chunk_embs: np.ndarray) -> np.ndarray:
    """Unweighted mean over chunks -> [hidden_dim].

    This is the frozen part of the program embedding: every function has weight 1/n.
    """
    if chunk_embs.shape[0] == 0:
        return np.zeros(chunk_embs.shape[1] if len(chunk_embs.shape) > 1 else 0, dtype=np.float32)
    return chunk_embs.mean(0).astype(np.float32)


