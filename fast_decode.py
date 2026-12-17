"""Dekod DeepSeek-OCR-2 nagrany jako graf CUDA.

Oryginalny `generate` z HF wywołuje na każdy token ok. 530 modułów Pythona, a
`moe_infer` w każdej warstwie MoE czeka na hosta. Na tym laptopie daje to
ok. 60 ms na token przy prawie bezczynnym GPU. Tutaj:

* prefill (obraz + prompt) idzie bez zmian przez `model.forward` z HF;
* KV trafia do statycznego bufora [warstwa, 1, głowy, Lmax, 128];
* jeden krok dekodu (embedding -> 12 warstw -> norm -> lm_head) jest nagrany
  jako graf CUDA, osobny dla każdego przedziału długości (co BUCKET pozycji),
  i odtwarzany jednym wywołaniem na token;
* zachłanny wybór i zakaz powtórzeń n-gramów działają jak w HF
  (NoRepeatNGramLogitsProcessor + argmax), ale ze słownikiem aktualizowanym
  przyrostowo zamiast przeliczania całej sekwencji co krok.

Matematyka kroku powtarza kolejność operacji z kodu HF (LlamaAttention eager,
DeepseekV2MoE, RMSNorm), łącznie z kontekstem autocast bf16, w którym `infer`
wywołuje `generate`.
"""
import math
import types

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

BUCKET = 1024


class GraphDecoder:
    def __init__(self, model, max_len=10240):
        self.lm = model
        self.m = model.model
        cfg = self.m.config
        self.layers = list(self.m.layers)
        a0 = self.layers[0].self_attn
        self.n_heads = a0.num_heads
        self.head_dim = a0.head_dim
        self.hidden = cfg.hidden_size
        self.max_len = max_len
        dev = next(model.parameters()).device
        dt = torch.bfloat16
        n = len(self.layers)
        shape = (n, 1, self.n_heads, max_len, self.head_dim)
        self.K = torch.zeros(shape, device=dev, dtype=dt)
        self.V = torch.zeros(shape, device=dev, dtype=dt)
        self.arange = torch.arange(max_len, device=dev)
        self.tok = torch.zeros((1, 1), device=dev, dtype=torch.long)
        self.pos = torch.zeros((1,), device=dev, dtype=torch.long)
        self.logits = None
        self.top = None
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.mask_min = torch.finfo(dt).min

        # Wagi ekspertów routowanych w jednym tensorze na warstwę; moduły
        # dostają widoki, więc pamięć się nie podwaja.
        self.moe = {}
        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            if not hasattr(mlp, "experts"):
                continue
            stacks = {}
            for name in ("gate_proj", "up_proj", "down_proj"):
                w = torch.stack([getattr(e, name).weight.data for e in mlp.experts])
                for j, e in enumerate(mlp.experts):
                    getattr(e, name).weight = torch.nn.Parameter(w[j], requires_grad=False)
                stacks[name] = w
            self.moe[i] = (stacks, mlp.experts[0].act_fn)

    # ---- jeden krok dekodu (nagrywany) ------------------------------------
    def _routed(self, i, x, topk_idx, topk_w):
        (w, act) = self.moe[i]
        idx = topk_idx[0]
        h = x[0]
        g = torch.einsum("kih,h->ki", w["gate_proj"][idx], h)
        u = torch.einsum("kih,h->ki", w["up_proj"][idx], h)
        o = torch.einsum("khi,ki->kh", w["down_proj"][idx], act(g) * u)
        return (o.type(topk_w.dtype) * topk_w[0][:, None]).sum(0, keepdim=True).type(o.dtype)

    def _step(self, L):
        pos_ids = self.pos.view(1, 1)
        h = self.m.embed_tokens(self.tok)
        valid = self.arange[:L] <= self.pos
        zero = torch.zeros((), device=h.device, dtype=h.dtype)
        neg = torch.full((), self.mask_min, device=h.device, dtype=h.dtype)
        mask = torch.where(valid, zero, neg).view(1, 1, 1, L)
        scale = math.sqrt(self.head_dim)
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            res = h
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = a.k_proj(x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            cos, sin = a.rotary_emb(v, pos_ids)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.K[i].index_copy_(2, self.pos, k)
            self.V[i].index_copy_(2, self.pos, v)
            kk = self.K[i][:, :, :L]
            vv = self.V[i][:, :, :L]
            w = torch.matmul(q, kk.transpose(2, 3)) / scale
            w = w + mask
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            o = torch.matmul(w, vv).transpose(1, 2).reshape(1, 1, -1)
            h = res + a.o_proj(o)

            res = h
            x = layer.post_attention_layernorm(h)
            mlp = layer.mlp
            if i in self.moe:
                topk_idx, topk_w, _ = mlp.gate(x)
                y = self._routed(i, x.view(-1, self.hidden), topk_idx, topk_w).view(1, 1, -1)
                if mlp.config.n_shared_experts is not None:
                    y = y + mlp.shared_experts(x)
            else:
                y = mlp(x)
            h = res + y
        h = self.m.norm(h)
        logits = self.lm.lm_head(h).float()[:, -1, :]
        return logits, logits.argmax(dim=-1)

    def _graph(self, L):
        g = self.graphs.get(L)
        if g is not None:
            return g
        # Rozgrzewka na bocznym strumieniu (zapisuje KV na bieżącej pozycji
        # tymi samymi wartościami, które potem zapisze odtworzenie grafu).
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step(L)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self.logits_out, self.top_out = self._step(L)
        self.graphs[L] = (g, self.logits_out, self.top_out)
        return self.graphs[L]

    # ---- zastępstwo dla model.generate -----------------------------------
    @torch.no_grad()
    def generate(self, input_ids, images=None, images_seq_mask=None, images_spatial_crop=None,
                 eos_token_id=None, streamer=None, max_new_tokens=8192,
                 no_repeat_ngram_size=20, **_):
        P = input_ids.shape[1]
        max_new_tokens = min(max_new_tokens, self.max_len - P)
        out = self.lm(
            input_ids=input_ids, images=images, images_seq_mask=images_seq_mask,
            images_spatial_crop=images_spatial_crop, use_cache=True, return_dict=True,
        )
        for i, (k, v) in enumerate(out.past_key_values):
            self.K[i][:, :, :P] = k
            self.V[i][:, :, :P] = v
        logits = out.logits[:, -1, :].float()
        del out

        ids = input_ids[0].tolist()
        n = no_repeat_ngram_size
        banned = {}
        if n and n > 0:
            for j in range(len(ids) - n + 1):
                banned.setdefault(tuple(ids[j:j + n - 1]), set()).add(ids[j + n - 1])
        if streamer is not None:
            streamer.put(input_ids.cpu())

        def pick(lg, top):
            if n and len(ids) + 1 >= n:
                ban = banned.get(tuple(ids[len(ids) - n + 1:]))
                if ban and top in ban:
                    lg = lg.clone()
                    lg[0, list(ban)] = -float("inf")
                    top = int(lg.argmax(dim=-1).item())
            return top

        new = []
        top = pick(logits, int(logits.argmax(dim=-1).item()))
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for step in range(max_new_tokens):
                ids.append(top)
                new.append(top)
                if n and len(ids) >= n:
                    banned.setdefault(tuple(ids[-n:-1]), set()).add(ids[-1])
                if streamer is not None:
                    streamer.put(torch.tensor([top]))
                if top == eos_token_id or step == max_new_tokens - 1:
                    break
                pos = len(ids) - 1
                self.tok.fill_(top)
                self.pos.fill_(pos)
                L = min(((pos // BUCKET) + 1) * BUCKET, self.max_len)
                g, lg, tp = self._graph(L)
                g.replay()
                top = pick(lg, int(tp.item()))
        if streamer is not None:
            streamer.end()
        return torch.tensor([ids], device=input_ids.device)


def install(model, max_len=10240):
    dec = GraphDecoder(model, max_len=max_len)
    model.generate = types.MethodType(lambda self, *a, **k: dec.generate(*a, **k), model)
    return dec
