"""CUDA graphs for d1-2B's one-question text requests, alone or packed together, under the checkpoint's engine.

A request of one question under d1's `set` attention reads all of itself both ways on its full-attention layers and
causally on its sliding-window and convolution layers. Up to `max_rows` such requests are packed back to back into
one row (prepacking: no padding between them, one pass over the weights for all) and padded at its end to a length
bucket. Each request, and the padding, is its own varlen segment (`cu`): full attention reads within a segment both
ways, sliding attention causally within it and its window, the convolution never reads across a segment's start,
and rotary positions restart at each segment. A request alone is the same with one segment. The forward is compiled
once for any length (inductor fuses it as the engine's own compile does), captured once per bucket, and replayed with
its inputs copied into the graph's buffers.

Only the answer slots' hidden states leave the graph, and only the readout's option tokens are projected (the
softmax over the options cancels the vocabulary's log-sum-exp); the engine's own pass, which takes anything else
(media, several questions, reads, longer rows), projects its slots the same way.
"""
from __future__ import annotations

import sys
from typing import NamedTuple

import numpy as np

TAIL = 8  # tokens the last two layers compute for a lone row answered at its end (the convolution's window is 7)
# ... and for one whose answers all sit near its end (a box: presence and four edges in its last 9 tokens), so that the
# convolution sees the 6 tokens before the first of them
TAIL_NEAR_END = 16


class _OptionScores(NamedTuple):
    logits: object
    forms: np.ndarray


def input_views(torch, buffer, length, max_slots):
    size = 8 * (2 * length + max_slots)
    ids, pos, slots = buffer[:size].view(torch.long).split([length, length, max_slots])
    return ids[None], buffer[size:].view(torch.int32), pos[None], slots


class _PackedInputs:
    """One reusable CPU allocation and one blocking copy per replay. The worker owns these buffers."""

    def __init__(self, torch, device, length, max_rows, max_slots):
        # The segment offsets are int32. Put them last so all int64 views stay aligned.
        size = 8 * (2 * length + max_slots)
        self.host = torch.empty(size + 4 * (max_rows + 2), dtype=torch.uint8, device='cpu')
        self.device = torch.empty_like(self.host, device=device)
        words = self.host.numpy()[:size].view(np.int64)
        self.ids, self.pos, self.slots = np.split(words, [length, 2 * length])
        self.ends = self.host.numpy()[size:].view(np.int32)
        self.sequence = np.arange(length)
        self.views = input_views(torch, self.device, length, max_slots)

    def copy(self, rows, at, pad, text_rows=None):
        self.ends.fill(len(self.ids))
        self.ends[0] = 0
        start = 0
        for i, row in enumerate(rows):
            end = start + len(row)
            self.ids[start:end] = row
            self.pos[start:end] = self.sequence[:len(row)]
            self.ends[i + 1] = end
            start = end
        self.ids[start:] = pad
        self.pos[start:] = self.sequence[:len(self.ids) - start]
        self.slots.fill(0)
        for i, (row, position) in enumerate(at):
            self.slots[i] = self.ends[row] + position
        if text_rows is not None:
            text_rows.stage(self.ids)
            self.ids[:] = self.sequence
        self.device.copy_(self.host)


class GraphPath:
    def __init__(self, model, torch, buckets=(64, 128, 256, 384, 512, 640, 768, 896, 1024), lone_max: int = 512,
                 max_rows: int = 4, compile: bool = True, text_rows=None):
        self.torch, self.model, self.engine = torch, model, model.engine
        self.lm = model.model.language_model
        cfg = self.lm.config
        self.kinds, self.window = cfg.layer_types, cfg.sliding_window
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.buckets = sorted(buckets)
        self.max_rows = max_rows  # requests packed into one replay (the server's batch)
        self.max_slots = 4 * max_rows  # answer slots a replay returns; a lone question has one a code
        # a request alone longer than this runs the engine's pass: its padding to a bucket costs more than the
        # launches a graph saves (829 tokens: 38 ms in the 1024 bucket, 34 ms in the engine's pass)
        self.lone_max = lone_max
        self.device = self.lm.embed_tokens.weight.device
        package = type(model).__module__.rsplit('.', 1)[0]
        self.rotate = sys.modules[package + '.modeling_lfm3'].apply_rotary_pos_emb
        self.prompt = sys.modules[package + '.prompt']
        self.slots = sys.modules[package + '.slots']
        self.text_rows = text_rows
        self.native_text = None
        self.head = model.get_output_embeddings().weight
        self.pad = self.engine.tokenizer.pad_token_id or 0
        positions = torch.arange(self.buckets[-1], device=self.device)[None]
        probe = self.lm.embed_tokens.weight[:1][None]
        with torch.no_grad():  # the model's own cos/sin (rounded to bfloat16 as its forward does)
            self.rope = {kind: self.lm.rotary_emb(probe, positions, kind) for kind in self.lm.rotary_emb.layer_types}
        if any(layer.conv.bias for layer in self.lm.layers if not layer.is_attention_layer):
            raise ValueError('the packed convolution assumes conv_bias false')
        self.original = self.engine._slot_logits
        self.run = self.forward
        if compile:  # under the inductor options the engine compiles with (`freezing`); the length is dynamic, so
            # every bucket captures the one compile (a compile per bucket took about a minute on an RTX 4090)
            under = sys.modules[package + '.runner']._under
            self.run = under(getattr(model, 'compile_options', None), torch.compile(self.forward))
        self.graphs: dict = {}
        self.pool = None
        self.inputs = {}
        self.old_readouts = self.engine._readouts
        self.option_table = None
        self.replays = 0

    def install(self) -> None:
        self.engine._slot_logits = self._slot_logits
        self.engine._readouts = self._readouts
        self._install_tail()

    def _install_tail(self) -> None:
        """A prefill-only shortcut for the engine's pass of one unpadded row whose answer is its last token (a long
        text, a picture): nothing after the forward reads a hidden state but that token's, so the last two layers
        (d1-2B: full attention, then a convolution) need only the last `TAIL` tokens. The attention layer still
        projects every token (its keys and values), then attends, gates, projects and runs its MLP for the tail's
        queries alone; the convolution layer, whose window is 7, runs on the tail alone. Its earlier positions are
        left as the layer before wrote them and never read. 8% of the linear layers' work and a sixth of the
        attention's, the answer's arithmetic unchanged. `lm.d1_tail_only`, the tail's length, turns it on for one
        pass: `TAIL` for an answer at the end, `TAIL_NEAR_END` for answers near it (a box question's)."""
        torch, lm, rotate = self.torch, self.lm, self.rotate
        last, before = lm.layers[-1], lm.layers[-2]
        lm.d1_tail_only = 0
        if last.is_attention_layer or self.kinds[-2] != 'full_attention':
            return
        full_last, full_before = last.forward, before.forward

        def ffn(layer, h):
            f = layer.feed_forward(layer.ffn_norm(h))
            return h + (layer.post_ffn_norm(f) if layer.use_sandwich_norm else f)

        def before_forward(hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
            if not lm.d1_tail_only:
                return full_before(hidden_states, position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, **kwargs)
            n = lm.d1_tail_only
            attn = before.self_attn
            b, t, _ = hidden_states.shape
            x = before.operator_norm(hidden_states)
            if type(attn.q_proj).__name__ == 'Part':  # the fused q/k/v/gate matmul, every token
                q, k, v, g = attn.q_proj.group[0](x).split(attn.q_proj.sizes, dim=-1)
            else:
                q, k, v, g = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x), attn.gate_proj(x)
            d = attn.head_dim
            q = attn.q_norm(q[:, -n:].reshape(b, n, -1, d)).transpose(1, 2)
            k = attn.k_norm(k.reshape(b, t, -1, d)).transpose(1, 2)
            v = v.reshape(b, t, -1, d).transpose(1, 2)
            cos, sin = position_embeddings
            q, _ = rotate(q, q, cos[:, -n:], sin[:, -n:])
            _, k = rotate(k, k, cos, sin)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=attn.scaling, enable_gqa=True)
            gate = torch.sigmoid(g[:, -n:]).unsqueeze(-1)
            y = attn.o_proj((out.transpose(1, 2) * gate).reshape(b, n, -1).contiguous())
            if before.use_sandwich_norm:
                y = before.post_operator_norm(y)
            return torch.cat([hidden_states[:, :-n], ffn(before, hidden_states[:, -n:] + y)], dim=1)

        def last_forward(hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
            if not lm.d1_tail_only:
                return full_last(hidden_states, position_embeddings=position_embeddings,
                                 attention_mask=attention_mask, **kwargs)
            n = lm.d1_tail_only
            tail = hidden_states[:, -n:]
            y = last.conv(hidden_states=last.operator_norm(tail), past_key_values=None, attention_mask=None)
            if last.use_sandwich_norm:
                y = last.post_operator_norm(y)
            return torch.cat([hidden_states[:, :-n], ffn(last, tail + y)], dim=1)

        before.forward, last.forward = before_forward, last_forward

    # ------------------------------------------------------------------ forward

    def _attention(self, attn, x, kind: str, cu, pos, length: int):
        torch = self.torch
        b, t, _ = x.shape
        shape = (b, t, -1, self.head_dim)
        q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        cos, sin = (r[:, pos] for r in self.rope[kind])  # positions restart at each segment
        q, k = self.rotate(q, k, cos, sin)
        q, k, v = (z.transpose(1, 2)[0].contiguous() for z in (q, k, v))  # (t, heads, d)
        if kind == 'sliding_attention':  # causal within each segment and the window
            out = torch.ops.aten._flash_attention_forward(q, k, v, cu, cu, length, length, 0.0, True, False,
                                                          scale=self.scale, window_size_left=self.window - 1,
                                                          window_size_right=0)[0]
        else:  # both ways within each segment
            out = torch.ops.aten._flash_attention_forward(q, k, v, cu, cu, length, length, 0.0, False, False,
                                                          scale=self.scale)[0]
        gate = torch.sigmoid(attn.gate_proj(x)).unsqueeze(-1)
        return attn.o_proj((out[None] * gate).reshape(b, t, -1))

    def _conv(self, conv, x, pos):
        """`Lfm3ShortConv` without padding: in_proj, B * x, the causal depthwise conv as d1's shifted sums in fp32
        (`depthwise.shifted_sum`, the same terms in the same order), each term kept only where it stays within the
        token's segment (`pos`: the token's distance from its segment's start), then C * conv and out_proj."""
        torch = self.torch
        b_, c_, xx = conv.in_proj(x).transpose(-1, -2).chunk(3, dim=-2)
        hs = b_ * xx
        weight = conv.conv.weight
        k, t = weight.shape[-1], hs.shape[-1]
        p, w = torch.nn.functional.pad(hs.to(weight.dtype), (k - 1, 0)).float(), weight[:, 0, :, None].float()
        out = sum(p[..., i:i + t] * w[:, i] * (pos >= k - 1 - i) for i in range(k)).to(weight.dtype)
        y = c_ * out.to(hs.dtype)
        return conv.out_proj(y.transpose(-1, -2).contiguous())

    def forward(self, ids, cu, pos, slots):
        length = ids.shape[1]
        h = (self.lm.embed_tokens(ids) if self.text_rows is None
             else self.torch.nn.functional.embedding(ids, self.text_rows.device_rows))
        for layer, kind in zip(self.lm.layers, self.kinds):
            x = layer.operator_norm(h)
            y = (self._attention(layer.self_attn, x, kind, cu, pos[0], length) if layer.is_attention_layer
                 else self._conv(layer.conv, x, pos))
            if layer.use_sandwich_norm:
                y = layer.post_operator_norm(y)
            h = h + y
            f = layer.feed_forward(layer.ffn_norm(h))
            if layer.use_sandwich_norm:
                f = layer.post_ffn_norm(f)
            h = h + f
        return self.lm.embedding_norm(h[0, slots])

    # ------------------------------------------------------------------ graphs

    def capture(self, length: int):
        torch = self.torch
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        if self.native_text is None:
            inputs = _PackedInputs(torch, self.device, length, self.max_rows, self.max_slots)
        else:
            inputs = self.native_text.inputs(length, self.max_rows, self.max_slots)
        self.inputs[length] = inputs
        inputs.copy([[self.pad] * (length - 1)], [], self.pad, self.text_rows)
        ids, cu, pos, slots = inputs.views
        torch._dynamo.mark_dynamic(ids, 1)
        torch._dynamo.mark_dynamic(pos, 1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # kernels chosen and workspaces made outside the capture
            for _ in range(2):
                self.run(ids, cu, pos, slots)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = self.run(ids, cu, pos, slots)
        self.graphs[length] = (graph, ids, cu, pos, slots, out)
        return self.graphs[length]

    def capture_all(self) -> None:
        for length in self.buckets:
            if length not in self.graphs:
                self.capture(length)

    def bucket(self, n: int) -> int | None:
        """The smallest bucket with at least one padding token (the padding segment is never empty)."""
        return next((b for b in self.buckets if b > n), None)

    def _packed(self, rows: list[list[int]], at: list[tuple[int, int]]):
        """Rows packed back to back in one replay; `at`: (row, position in the row) of each slot, in order."""
        length = self.bucket(sum(map(len, rows)))
        graph, _, _, _, _, out = self.graphs.get(length) or self.capture(length)
        self.inputs[length].copy(rows, at, self.pad, self.text_rows)
        graph.replay()
        self.replays += 1
        return out[:len(at)].clone()

    # ------------------------------------------------------------------ engine

    def _eligible(self, seqs, batch, slots, pointer) -> bool:
        if (pointer is not None or self.engine.attention != 'set' or len(batch) > self.max_rows
                or len(slots) > self.max_slots):
            return False
        for b in batch:
            _, _, ids, _, question, ends, inputs = seqs[b]
            if inputs or question is None or max(question) != 1:
                return False
        total = sum(len(seqs[b][2]) for b in batch)
        return (len(batch) > 1 or total < self.lone_max) and self.bucket(total) is not None

    def _options(self, hidden, index):
        """The slots' logits over the vocabulary with only the option tokens `index` computed, the rest zero: the
        readout softmaxes over the options alone, so the vocabulary's other logits never reach an answer."""
        logz = self.torch.zeros(hidden.shape[0], self.head.shape[0], device=hidden.device)
        logz[:, index] = self.torch.nn.functional.linear(hidden, self.head[index]).float()
        return logz

    def _readouts(self, qs, logz, tempered):
        if not isinstance(logz, _OptionScores):
            return self.old_readouts(qs, logz, tempered)
        # Match the checkpoint's float64 calibration and reduction order.
        logits = logz.logits.contiguous().cpu().numpy()
        calibration = self.engine.calibration
        temperatures = [calibration.temperature(q) if t and calibration is not None else 1.0
                        for q, t in zip(qs, tempered)]
        scorer = self.native_text or self.text_rows
        if scorer is not None:
            return scorer.readouts(logits, logz.forms, temperatures)
        scores = logits[:, logz.forms].max(-1).astype(np.float64)
        scores /= np.asarray(temperatures)[:, None]
        exps = np.exp(scores - scores.max(-1, keepdims=True))
        return (exps / exps.sum(-1, keepdims=True)).tolist()

    def _compact(self, hidden, table):
        # Keep only the most recent small option set. Preserve the original sorted projection order.
        if self.option_table is not table:
            ordered = sorted(table[0])
            if self.text_rows is None:
                index = self.torch.tensor(ordered, dtype=self.torch.long, device=self.device)
                self.option_weights = self.head[index]
            else:
                self.option_weights = self.text_rows.select(ordered)
            self.option_forms = np.searchsorted(ordered, table[2])[table[1]]
            self.option_table = table
        logits = self.torch.nn.functional.linear(hidden, self.option_weights).float()
        return _OptionScores(logits, self.option_forms)

    def _slot_logits(self, seqs, batch, slots, pointer):
        eligible = self._eligible(seqs, batch, slots, pointer)
        if eligible and slots:
            tables = [self.prompt.readout_table(self.engine.tokenizer, s[2]) for s in slots]
            table = tables[0]
            if len(table[0]) <= 256 and all(t is table for t in tables):
                hidden = self._packed([seqs[b][2] for b in batch], [(s[0], s[3]) for s in slots])
                return self._compact(hidden, table), None
        if self.text_rows is not None:
            raise ValueError('Mapped rows require short text and a shared compact option table')
        tokens = sorted({t for s in slots if not isinstance(s[2], self.prompt.Position)
                         for t in self.prompt.readout_table(self.engine.tokenizer, s[2])[0]})
        index = self.torch.tensor(tokens, dtype=self.torch.long, device=self.device)
        if not eligible:
            # the engine's own pass, its slots projected on the option tokens only (`slots.output_head`)
            head = self.slots.output_head
            self.slots.output_head = lambda model: (lambda x: self._options(x, index))
            ids = seqs[batch[0]][2]
            tail = 0
            if len(batch) == 1 and pointer is None and self.engine.attention == 'set':
                first = min(s[3] for s in slots)
                if all(s[3] == len(ids) - 1 for s in slots):
                    tail = TAIL
                elif first >= len(ids) - TAIL_NEAR_END + 6:  # the convolution reads the 6 tokens before each answer
                    tail = TAIL_NEAR_END
            self.lm.d1_tail_only = tail if len(ids) > 2 * tail else 0
            try:
                return self.original(seqs, batch, slots, pointer)
            finally:
                self.slots.output_head = head
                self.lm.d1_tail_only = 0
        hidden = self._packed([seqs[b][2] for b in batch], [(s[0], s[3]) for s in slots])
        return self._options(hidden, index), None
