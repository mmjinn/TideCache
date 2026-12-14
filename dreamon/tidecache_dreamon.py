# Copyright 2026 The TideCache authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# The sampling half of `InfillGenerator.infill` (marked below) follows
# `MDMGenerator.batch_generate_with_expand_as_token` of DreamOn
# (https://github.com/DreamLM/DreamOn, Apache-2.0); the only addition there is
# the bookkeeping of the survivor map.
"""TideCache on DreamOn (variable-length code infilling), batch size one.

Sequence layout:  [ prefix | gap (masks; grows and shrinks) | suffix + eos ]

Methods
  nocache     full recomputation at every step.
  prefix      prefix-only caching: the prefix K/V are reused, everything from the
              gap onwards is recomputed at every step.
  full_reuse  shift-unaware reuse of the prefix and suffix K/V; the suffix keys
              keep the positions they were written at.
  tidecache   DisCo + DriCo (Sec. 4 of the paper). Every token that is unchanged
              since the snapshot is served from the cache, with its key re-rotated
              by its net displacement (Eq. 4, Prop. 1). Mask tokens, edited tokens
              and a window of w tokens around each edit are recomputed (Eq. 6).

Every method except nocache rebuilds its snapshot with a full forward pass every
K steps (`refresh_every`). Keys and values are cached in the model's native
post-RoPE layout, so the model code is used unchanged.
"""
import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache

from eval.generator import MDMGenerator, sample_tokens      # DreamOn repository

METHODS = ("nocache", "prefix", "full_reuse", "tidecache")


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class RegionCache(Cache):
    """Baselines: K/V of one prefix block and one suffix block, served unchanged.

    `update` receives the freshly computed K/V of the recomputed block and
    returns [ prefix | fresh | suffix ].
    """

    def __init__(self):
        super().__init__()
        self.pk, self.pv, self.sk, self.sv = {}, {}, {}, {}
        self.n_layers = 0

    def snapshot(self, full_cache, prefix_end, suffix_start, suffix_end):
        self.n_layers = len(full_cache.key_cache)
        for i in range(self.n_layers):
            k, v = full_cache.key_cache[i], full_cache.value_cache[i]
            self.pk[i] = k[:, :, :prefix_end, :].clone()
            self.pv[i] = v[:, :, :prefix_end, :].clone()
            self.sk[i] = k[:, :, suffix_start:suffix_end, :].clone()
            self.sv[i] = v[:, :, suffix_start:suffix_end, :].clone()

    def update(self, k, v, layer_idx, cache_kwargs=None):
        return (torch.cat([self.pk[layer_idx], k, self.sk[layer_idx]], dim=2),
                torch.cat([self.pv[layer_idx], v, self.sv[layer_idx]], dim=2))

    def get_seq_length(self, layer_idx=0):
        return 0


class SurvivorCache(Cache):
    """TideCache: full-length K/V assembled from the snapshot and the fresh rows.

    A reused position j is served the snapshot entry of its survivor-map image
    sigma(j); its key is re-rotated by the displacement delta_j = j - sigma(j)
    (Eq. 4), which Prop. 1 shows to be exact up to content drift. Values carry no
    position and are served as stored. The rotation is always applied to the
    snapshot entry by the total displacement, so rotations never compound.
    """

    def __init__(self, rotary_emb):
        super().__init__()
        self.k, self.v = {}, {}
        self.rotary_emb = rotary_emb
        self.n_layers = 0
        self.n_rot = 0

    def snapshot(self, full_cache):
        self.n_layers = len(full_cache.key_cache)
        for i in range(self.n_layers):
            self.k[i] = full_cache.key_cache[i].clone()
            self.v[i] = full_cache.value_cache[i].clone()

    def plan(self, length, active, reused, source):
        """length: current sequence length; active: positions recomputed at this
        step; reused: positions served from the snapshot; source: sigma(reused)."""
        self.length, self.active, self.reused, self.source = length, active, reused, source
        self._cos = self._sin = None
        self.n_rot = 0
        if reused.numel() == 0:
            return
        delta = (reused - source).to(torch.float32)
        if bool((delta != 0).any()):
            self.n_rot = int((delta != 0).sum())
            cos, sin = self.rotary_emb(self.k[0], delta.abs().unsqueeze(0))
            sign = torch.sign(delta).to(cos.dtype)
            self._cos = cos[:, None, :, :]
            self._sin = (sin * sign[None, :, None])[:, None, :, :]

    def update(self, k, v, layer_idx, cache_kwargs=None):
        sk, sv = self.k[layer_idx], self.v[layer_idx]
        B, H, _, D = sk.shape
        nk = sk.new_zeros((B, H, self.length, D))
        nv = sv.new_zeros((B, H, self.length, D))
        if self.reused.numel():
            ks = sk[:, :, self.source, :]
            vs = sv[:, :, self.source, :]
            if self._cos is not None:                       # DisCo: R_delta applied to the stored key
                ks = (ks * self._cos + rotate_half(ks) * self._sin).to(ks.dtype)
            nk[:, :, self.reused, :] = ks
            nv[:, :, self.reused, :] = vs
        nk[:, :, self.active, :] = k
        nv[:, :, self.active, :] = v
        return nk, nv

    def get_seq_length(self, layer_idx=0):
        return 0


class InfillGenerator(MDMGenerator):
    """DreamOn infilling for one sequence with a selectable caching method.

    Set before each call: `prefix_len` (number of prefix tokens, BOS included).
    Statistics of the last call: `n_full` / `n_cached` forward passes,
    `n_insert` / `n_delete` length edits, `flops` (analytic, see `forward_flops`).
    """

    method = "tidecache"
    refresh_every = 16          # K
    window = 0                  # w
    prefix_len = 0

    # ---- analytic FLOPs of one forward pass (bf16, batch size one) ----
    def forward_flops(self, n_query, n_kv, n_rot=0):
        c = self.model.config
        d, inter, layers, vocab = c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.vocab_size
        head_dim = d // c.num_attention_heads
        dq, dk = c.num_attention_heads * head_dim, c.num_key_value_heads * head_dim
        qkv = 2 * n_query * d * (dq + 2 * dk)
        attn = 4 * n_query * n_kv * dq
        out = 2 * n_query * d * d
        ffn = 6 * n_query * d * inter
        head = 2 * n_query * d * vocab
        rerot = 6 * n_rot * dk                              # re-rotation of the served keys
        return layers * (qkv + attn + out + ffn + rerot) + head

    @torch.no_grad()
    def infill(self, input_ids):
        assert self.method in METHODS
        self.n_full = self.n_cached = self.n_insert = self.n_delete = 0
        self.flops = self.flops_rerot = 0.0
        dev = input_ids.device
        max_tokens = min(self.max_tokens, input_ids.shape[1] + self.max_gen_len - self.min_gen_len)
        x = F.pad(input_ids, (0, max_tokens - input_ids.shape[1]), value=self.mask_id)
        gap_len = self.min_gen_len
        expand_budget = self.expand_budget
        P, w, K = self.prefix_len, self.window, self.refresh_every

        tide = self.method == "tidecache"
        cache = SurvivorCache(self.model.model.rotary_emb) if tide else RegionCache()
        x_snap = None                                                   # tokens at the snapshot
        sigma = torch.full((max_tokens,), -1, dtype=torch.long, device=dev)   # survivor map; -1 = no snapshot entry
        since_refresh = 10 ** 9

        for _ in range(self.steps):
            length = input_ids.shape[1] - self.min_gen_len + gap_len
            attention_mask = torch.ones([1, length], dtype=torch.int16, device=dev)
            attention_mask = F.pad(attention_mask, (0, max_tokens - length), value=0)
            mask_index = (x == self.mask_id) & (attention_mask == 1)
            if torch.all(~mask_index[:, :length]):
                break
            gap_start, gap_end = P, P + gap_len

            if self.method == "nocache" or cache.n_layers == 0 or since_refresh >= K:
                # ---- full forward pass; rebuilds the snapshot ----
                full = DynamicCache()
                out = self.model(x[:, :length], attention_mask=None,
                                 position_ids=torch.arange(length, device=dev).unsqueeze(0),
                                 past_key_values=full, use_cache=True)
                shifted = torch.cat([out.logits[:, :1], out.logits[:, :-1]], dim=1)   # the output head is shifted by one
                logits = x.new_zeros((1, max_tokens, shifted.shape[-1]), dtype=shifted.dtype)
                logits[:, :length] = shifted
                if self.method == "prefix":
                    cache.snapshot(full, gap_start - 1, length, length)
                elif self.method == "full_reuse":
                    cache.snapshot(full, gap_start - 1, gap_end, length)
                elif tide:
                    cache.snapshot(full)
                    x_snap = x[0, :length].clone()
                    sigma = torch.full((max_tokens,), -1, dtype=torch.long, device=dev)
                    sigma[:length] = torch.arange(length, device=dev)
                since_refresh = 0
                self.n_full += 1
                self.flops += self.forward_flops(length, length)

            elif not tide:
                # ---- baselines: recompute one contiguous block against the cached regions ----
                # position gap_start-1 is included because its output decides the first mask
                end = length if self.method == "prefix" else gap_end
                out = self.model(x[:, gap_start - 1:end], attention_mask=None,
                                 position_ids=torch.arange(gap_start - 1, end, device=dev).unsqueeze(0),
                                 past_key_values=cache, use_cache=True)
                logits = x.new_zeros((1, max_tokens, out.logits.shape[-1]), dtype=out.logits.dtype)
                logits[:, gap_start:gap_end] = out.logits[:, :gap_len, :]
                self.n_cached += 1
                self.flops += self.forward_flops(end - gap_start + 1, length)

            else:
                # ---- TideCache: active set A_t = N_w(E_t) U D_t (Eq. 6) ----
                xs, sg = x[0, :length], sigma[:length]
                survivor = sg >= 0
                unchanged = torch.zeros_like(survivor)
                if bool(survivor.any()):
                    unchanged[survivor] = xs[survivor] == x_snap[sg[survivor]]
                is_mask = xs == self.mask_id
                active = ~(survivor & unchanged) | is_mask          # edited or inserted tokens, and the decision set D_t
                before_mask = torch.zeros_like(active)
                before_mask[:-1] = is_mask[1:]                      # shifted head: the output at m-1 decides mask m
                active = active | before_mask
                if w > 0:
                    seam = torch.zeros_like(active)                 # both neighbours of a deletion
                    seam[1:] = survivor[1:] & survivor[:-1] & (sg[1:] > sg[:-1] + 1)
                    seam[:-1] = seam[:-1] | seam[1:].clone()
                    active = active | seam
                    active = F.max_pool1d(active.float().view(1, 1, -1), 2 * w + 1, 1, w).view(-1) > 0
                a_idx = active.nonzero(as_tuple=True)[0]
                r_idx = (~active).nonzero(as_tuple=True)[0]
                cache.plan(length, a_idx, r_idx, sg[r_idx])

                out = self.model(x[:, a_idx], attention_mask=None, position_ids=a_idx.unsqueeze(0),
                                 past_key_values=cache, use_cache=True)
                logits = x.new_zeros((1, max_tokens, out.logits.shape[-1]), dtype=out.logits.dtype)
                row_of = torch.full((length,), -1, dtype=torch.long, device=dev)
                row_of[a_idx] = torch.arange(a_idx.numel(), device=dev)
                m_pos = is_mask.nonzero(as_tuple=True)[0]
                rows = row_of[(m_pos - 1).clamp(min=0)]
                ok = rows >= 0
                logits[0, m_pos[ok]] = out.logits[0, rows[ok]]
                self.n_cached += 1
                self.flops += self.forward_flops(a_idx.numel(), length, cache.n_rot)
                self.flops_rerot += self.forward_flops(0, 0, cache.n_rot)
            since_refresh += 1

            # ==== sampling and length edits: as in DreamOn, plus the survivor map ====
            logits = logits[mask_index]
            if length == max_tokens or expand_budget == 0:
                logits[:, self.expand_id] -= 1e9
            confidence, x0 = sample_tokens(logits, temperature=self.temperature, top_p=self.top_p,
                                           top_k=self.top_k, neg_entropy=True)
            x0_ = torch.zeros_like(x0, device=self.device, dtype=torch.long) + self.mask_id
            _, transfer_index = torch.topk(confidence, 1)               # one token per step
            x0_[transfer_index] = x0[transfer_index].clone()
            x[mask_index] = x0_

            if self.pad_eos_to_right:
                x_seq = x[0]
                eos_indices = (x_seq == self.tokenizer.eos_id).nonzero(as_tuple=True)
                if len(eos_indices[0]) > 0:
                    first_eos_idx = eos_indices[0][0].item()
                    position_mask = torch.arange(x_seq.size(0), device=dev) >= first_eos_idx
                    replace_mask = position_mask & mask_index[0]
                    x_seq.masked_fill_(replace_mask, self.tokenizer.eos_id)
                    x = x_seq.unsqueeze(0)

            none = torch.tensor([-1], dtype=torch.long, device=dev)
            expand_indices = (x[0] == self.expand_id).nonzero(as_tuple=False).squeeze(1)
            self.n_insert += int(expand_indices.numel())
            if expand_indices.numel() > 0:                              # [expand] -> two masks (insertion)
                for idx in sorted(expand_indices.tolist(), reverse=True):
                    x = torch.cat((x[:, :idx], torch.tensor([[self.mask_id, self.mask_id]], device=dev),
                                   x[:, idx + 1:]), dim=1)
                    sigma = torch.cat((sigma[:idx], none, none, sigma[idx + 1:]))
                    gap_len += 1
                    expand_budget -= 1
                    if x.shape[1] > max_tokens:
                        x = x[:, :max_tokens]
                        sigma = sigma[:max_tokens]
            if self.delete_eos_token:                                   # eos predicted at a mask -> deletion
                eos_indices = ((x[0] == self.tokenizer.eos_id) & (mask_index[0] == 1)).nonzero(as_tuple=False).squeeze(1)
                self.n_delete += int(eos_indices.numel())
                for idx in sorted(eos_indices.tolist(), reverse=True):
                    x = torch.cat((x[:, :idx], x[:, idx + 1:],
                                   torch.tensor([[self.mask_id]], device=dev)), dim=1)
                    sigma = torch.cat((sigma[:idx], sigma[idx + 1:], none))
                    gap_len -= 1

        return x, gap_len
