"""Trained adapter heads of the Clew program encoder: trainable copies of the first k_f=7 and last k_t=7 Qwen decoder
layers, each followed by an attention pool over the program's chunks.
Program embedding = [frozen mean-pooled Qwen (1536) | first adapter output (1536) | last adapter output (1536)] = 4608-d."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


class TrainableSplitHead(nn.Module):
    """A trainable copy of the last k_t decoder layers of a frozen Qwen model.

    The last k_t entries of the frozen model's decoder layer list are deep-copied into a fresh
    nn.ModuleList with requires_grad=True; the frozen model itself is left unchanged.  The head
    takes the frozen hidden state hidden_states[n_layers-k_t+1] (the output of decoder layer n_layers-k_t,
    counting from 0) and runs it through the copied layers only, producing a new [B, T, D]
    hidden-state sequence.  The trained weights expect exactly this input.
    """

    def __init__(self, frozen_model, k_t: int):
        """
        Args:
            frozen_model: The HF AutoModel (Qwen2.5-Coder-1.5B) with frozen parameters.
            k_t: Number of last layers to copy and make trainable (e.g., 7 for L=28).
        """
        super().__init__()
        self.k_t = k_t

        # Get the original decoder layers from the frozen model
        # Qwen2.5-Coder structure: model.layers is nn.ModuleList (when using AutoModel.from_pretrained)
        original_layers = frozen_model.layers
        n_layers = len(original_layers)

        # Extract the last k_t layers
        layers_to_copy = original_layers[n_layers - k_t :]

        # Deep-copy each layer to ensure no weight sharing
        self.copied_layers = nn.ModuleList([
            copy.deepcopy(layer) for layer in layers_to_copy
        ])

        # Ensure all copied parameters are trainable
        self.copied_layers.requires_grad_(True)

        # Store rotary embedding module (frozen, used to compute position embeddings)
        # This is NOT trainable; it's just needed to compute position embeddings
        self.rotary_emb = copy.deepcopy(frozen_model.rotary_emb)
        self.rotary_emb.requires_grad_(False)

        # No extra norm: the Qwen2 decoder layers apply their own layer norms.

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run hidden_states through the copied decoder layers (no extra norm; the layers apply their own).

        Args:
            hidden_states: [B, T, D] input hidden states (hidden_states[n_layers-k_t+1] of the frozen model).
            attention_mask: [B, T] or [B, 1, T, T] attention mask (optional).
            position_ids: [B, T] position indices (optional; if not provided, inferred from seq_len).

        Returns:
            hidden_states: [B, T, D] output after passing through all k_t copied layers.
        """
        # Infer position_ids if not provided
        if position_ids is None:
            B, T, _ = hidden_states.shape
            device = hidden_states.device
            position_ids = torch.arange(T, dtype=torch.long, device=device).unsqueeze(0)
            # Expand to batch size
            if B > 1:
                position_ids = position_ids.expand(B, -1)

        # Compute position embeddings (cos, sin for rotary embeddings)
        # rotary_emb.forward(hidden_states, position_ids) -> (cos, sin)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Pass through each copied decoder layer
        for layer in self.copied_layers:
            layer_out = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
            )
            # Each Qwen2DecoderLayer returns just hidden_states (not a tuple in this mode)
            hidden_states = layer_out if isinstance(layer_out, torch.Tensor) else layer_out[0]

        # Note: Qwen2DecoderLayers already apply layer norms internally, so skip additional norm
        return hidden_states


class TrainableFirstHead(nn.Module):
    """A trainable copy of the first k_f decoder layers of a frozen Qwen model.

    The first k_f entries of the frozen model's decoder layer list are deep-copied into a fresh
    nn.ModuleList with requires_grad=True.  The head takes the embedding-layer output of the
    frozen model and runs it through the copied layers only, producing a new [B, T, D]
    hidden-state sequence.
    """

    def __init__(self, frozen_model, k_f: int):
        """
        Args:
            frozen_model: The HF AutoModel (Qwen2.5-Coder-1.5B) with frozen parameters.
            k_f: Number of first layers to copy and make trainable (e.g., 7 for L=28).
        """
        super().__init__()
        self.k_f = k_f

        # Get the original decoder layers from the frozen model
        original_layers = frozen_model.layers

        # Extract the first k_f layers
        layers_to_copy = original_layers[:k_f]

        # Deep-copy each layer to ensure no weight sharing
        self.copied_layers = nn.ModuleList([
            copy.deepcopy(layer) for layer in layers_to_copy
        ])

        # Ensure all copied parameters are trainable
        self.copied_layers.requires_grad_(True)

        # Store rotary embedding module (frozen, used to compute position embeddings)
        self.rotary_emb = copy.deepcopy(frozen_model.rotary_emb)
        self.rotary_emb.requires_grad_(False)

        # No extra norm: the Qwen2 decoder layers apply their own layer norms.

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run hidden_states through the copied decoder layers (no extra norm; the layers apply their own).

        Args:
            hidden_states: [B, T, D] input hidden states (from layer 0 / embedding layer).
            attention_mask: [B, T] or [B, 1, T, T] attention mask (optional).
            position_ids: [B, T] position indices (optional; if not provided, inferred from seq_len).

        Returns:
            hidden_states: [B, T, D] output after passing through all k_f copied layers.
        """
        # Infer position_ids if not provided
        if position_ids is None:
            B, T, _ = hidden_states.shape
            device = hidden_states.device
            position_ids = torch.arange(T, dtype=torch.long, device=device).unsqueeze(0)
            # Expand to batch size
            if B > 1:
                position_ids = position_ids.expand(B, -1)

        # Compute position embeddings (cos, sin for rotary embeddings)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Pass through each copied decoder layer
        for layer in self.copied_layers:
            layer_out = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
            )
            # Each Qwen2DecoderLayer returns just hidden_states (not a tuple in this mode)
            hidden_states = layer_out if isinstance(layer_out, torch.Tensor) else layer_out[0]

        # Note: Qwen2DecoderLayers already apply layer norms internally, so skip additional norm
        return hidden_states


class ChunkAttentionPool(nn.Module):
    """Learned single-query attention pooling over a variable-length, masked set of
    chunk embeddings.

    Args:
        dim: dimensionality of each chunk embedding (e.g. 1536 for Qwen2.5-Coder-1.5B).
        hidden: dimensionality of the internal attention-score projection (small MLP),
            default 128.

    A single learned query vector scores each chunk via a small MLP over the chunk
    embedding. The attention mechanism:
      - self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
      - logits = self.score(chunk_embs).squeeze(-1)  # [B, K]
      - masked_logits = logits.masked_fill(~mask, float('-inf'))
      - alpha = softmax(masked_logits, dim=-1)  # [B, K]
      - pooled = (alpha.unsqueeze(-1) * chunk_embs).sum(dim=1)  # [B, dim]

    Returns:
        forward(chunk_embs: FloatTensor [B, K, dim], mask: BoolTensor [B, K]) ->
            (pooled: FloatTensor [B, dim], alpha: FloatTensor [B, K])

    The attention weights are returned too (which functions dominate a program's
    representation).

    K is the padded max-chunks-per-batch dimension; mask[b,k]=True means chunk k of
    program b is real (not padding).  A row whose mask is all-False raises ValueError.
    """

    def __init__(self, dim: int, hidden: int = 128):
        """Initialize the attention pooling module.

        Args:
            dim: dimensionality of chunk embeddings
            hidden: dimensionality of hidden layer in scoring MLP
        """
        super().__init__()
        self.dim = dim
        self.hidden = hidden

        # Small MLP to score each chunk: h_i -> scalar logit
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

    def forward(
        self,
        chunk_embs: torch.FloatTensor,
        mask: torch.BoolTensor
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        """Attend over chunk embeddings and produce weighted sum.

        Args:
            chunk_embs: [B, K, dim] float tensor of chunk embeddings
            mask: [B, K] bool tensor where True means the chunk is real (not padding)

        Returns:
            pooled: [B, dim] weighted sum of chunk embeddings
            alpha: [B, K] attention weights (softmax scores)

        Raises:
            ValueError: if any batch element has all-False mask (no real chunks)
        """
        # Check for all-False mask rows (guard against div-by-zero / all-nan)
        real_counts = mask.sum(dim=1)  # [B]
        if (real_counts == 0).any():
            raise ValueError(
                f"Cannot pool program with zero real chunks. "
                f"Batch element(s) with no real chunks: "
                f"{torch.where(real_counts == 0)[0].tolist()}"
            )

        # Score each chunk: [B, K, dim] -> [B, K, 1] -> [B, K]
        logits = self.score(chunk_embs).squeeze(-1)  # [B, K]

        # Mask out padding: set padded positions to -inf
        masked_logits = logits.masked_fill(~mask, float('-inf'))

        # Softmax over the chunk dimension (only real chunks contribute)
        alpha = torch.softmax(masked_logits, dim=-1)  # [B, K]

        # Weighted sum: broadcast alpha [B, K] -> [B, K, 1], multiply by embeddings [B, K, dim]
        pooled = (alpha.unsqueeze(-1) * chunk_embs).sum(dim=1)  # [B, dim]

        return pooled, alpha


def compute_embedding(prog_data, frozen_vec, first_head, last_head, first_agg, last_agg, device):
    hidden_at_start = prog_data["hidden_at_start"].float()
    hidden_at_split = prog_data["hidden_at_split"].float()
    token_mask = prog_data["token_mask"]
    n_chunks = prog_data["n_chunks"]

    first_embs = []
    for c in range(n_chunks):
        out = first_head(hidden_at_start[c:c + 1])
        mask_one = token_mask[c:c + 1]
        n_tok = mask_one.sum().clamp(min=1)
        first_embs.append((out * mask_one.unsqueeze(-1)).sum(dim=1) / n_tok)
    first_stack = torch.cat(first_embs, dim=0).unsqueeze(0)
    chunk_mask = torch.ones(n_chunks, dtype=torch.bool, device=device).unsqueeze(0)
    first_out, _ = first_agg(first_stack, chunk_mask)

    last_embs = []
    for c in range(n_chunks):
        out = last_head(hidden_at_split[c:c + 1])
        mask_one = token_mask[c:c + 1]
        n_tok = mask_one.sum().clamp(min=1)
        last_embs.append((out * mask_one.unsqueeze(-1)).sum(dim=1) / n_tok)
    last_stack = torch.cat(last_embs, dim=0).unsqueeze(0)
    last_out, _ = last_agg(last_stack, chunk_mask)

    frozen = torch.tensor(frozen_vec, device=device, dtype=torch.float32).unsqueeze(0)
    return torch.cat([frozen, first_out, last_out], dim=-1)


def load_encoder(ckpt_path, device="cpu", model_name="Qwen/Qwen2.5-Coder-1.5B"):
    """Rebuild the two adapter heads from the public Qwen weights and load the trained state.  ckpt_path:
    encoder_adapters.safetensors (+ encoder_adapters.config.json next to it, the Hugging Face layout) or
    encoder_adapters.pt."""
    from pathlib import Path
    ckpt_path = Path(ckpt_path)
    if ckpt_path.suffix == '.safetensors':
        import json
        from safetensors.torch import load_file
        cfg = json.load(open(ckpt_path.with_name(ckpt_path.stem + '.config.json')))
        flat = load_file(str(ckpt_path))
        ck = {k: cfg[k] for k in ('k_f', 'k_t', 'hidden_dim')}
        for part in ('first_head', 'last_head', 'first_aggregator', 'last_aggregator'):
            ck[part] = {k[len(part) + 1:]: v for k, v in flat.items() if k.startswith(part + '.')}
        del flat
    else:
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    k_f, k_t, hidden_dim = ck['k_f'], ck['k_t'], ck['hidden_dim']
    from transformers import AutoModel
    frozen_qwen = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
    frozen_qwen.eval()
    for p in frozen_qwen.parameters():
        p.requires_grad_(False)
    first_head = TrainableFirstHead(frozen_qwen, k_f).float()
    last_head = TrainableSplitHead(frozen_qwen, k_t).float()
    del frozen_qwen
    first_agg = ChunkAttentionPool(dim=hidden_dim, hidden=128)
    last_agg = ChunkAttentionPool(dim=hidden_dim, hidden=128)
    first_head.load_state_dict(ck['first_head'])
    last_head.load_state_dict(ck['last_head'])
    first_agg.load_state_dict(ck['first_aggregator'])
    last_agg.load_state_dict(ck['last_aggregator'])
    first_head.to(device).eval(); last_head.to(device).eval()
    first_agg.to(device).eval(); last_agg.to(device).eval()
    return first_head, last_head, first_agg, last_agg
