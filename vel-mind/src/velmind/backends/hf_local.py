"""Backend locale in-process (PyTorch + Transformers) con accesso ai pesi.

È l'unico backend che supporta la **modalità latente** del documento di design:

* ``GenRequest.soft_tokens`` ``[n, d]`` + ``soft_positions`` (indici nella lista di
  token del prompt, come restituita da :meth:`HFLocalBackend.encode`): i vettori
  sostituiscono gli embedding in quelle posizioni (``inputs_embeds``). Così
  encoder dei sensi e teste d'ascolto iniettano vettori nel flusso interno.
* ``GenRequest.capture_layer`` + ``capture_positions``: stati nascosti alle
  posizioni date, restituiti in ``GenResult.hidden`` (``np.float16`` ``[n_pos, d]``).
  ``capture_layer`` indicizza la tupla ``output_hidden_states`` di Transformers:
  0 = uscita degli embedding, ``L`` = uscita del blocco ``L``; l'ultimo elemento
  (``L = num_layers``) è **dopo** la norma finale. Posizioni negative contano
  dalla fine del prompt (``-1`` = ultimo token del prompt).

Altre caratteristiche:

* batching con padding a sinistra e KV cache, campionamento
  ``temperature``/``top_p`` con un ``torch.Generator`` per richiesta (seed della
  richiesta, oppure derivato da ``request_id``): stesso batch + stesso seed =
  stesso output. Il sampling avviene su CPU (copia delle probabilità di una riga
  per token) per garantire la riproducibilità indipendente dal device.
* stop strings, EOS, ``max_tokens``.
* ``Constraint("choice")``: **scoring esatto** di tutte le candidate (un forward
  batchato, somma delle log-prob dei token candidata); si sceglie l'argmax
  (temperatura 0) o si campiona da ``softmax(score / T)``. Non si include
  la probabilità di EOS dopo la candidata, quindi candidate di lunghezze diverse
  sono confrontate sulla log-prob della sola stringa.
* ``Constraint("regex")``: maschera dei token a ogni passo con il modulo ``regex``
  (``fullmatch(..., partial=True)``). La maschera si calcola con una DFS sul trie
  dei token potando i rami non più prefissi di un match; il risultato è in cache
  per prefisso (LRU ``mask_cache_size``). **Costo**: ~un match parziale per nodo
  viabile del trie a ogni stato nuovo, cioè da millisecondi (vocabolario piccolo,
  come il tokenizer della lingua inventata) a ~secondo per passo con vocabolari
  da 150k token e pattern molto permissivi (``[a-z]+``). Per insiemi finiti di
  stringhe preferire ``choice``. I token il cui testo non è valido isolatamente
  (byte UTF-8 parziali) sono esclusi sotto vincolo regex. L'EOS è ammesso
  soltanto quando il testo corrente è un match completo.
* LoRA con nome (``GenRequest.lora``) tramite ``peft``: le richieste sono
  raggruppate per adapter; senza ``lora`` l'adapter è disattivato.
  ``prefix_cache`` è ``False``: non c'è riuso del KV tra richieste.
* con ``logprobs=k`` restituisce i top-k token per passo dalla distribuzione
  grezza (temperatura 1, senza maschere).
"""
from __future__ import annotations

import contextlib
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .base import Capabilities, GenRequest, GenResult, UsageMeter


def _need_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("HFLocalBackend richiede torch (pip install 'velmind[torch]')") from e
    import torch as _t

    return _t


@dataclass
class _Row:
    idx: int
    req: GenRequest
    ids: list[int]
    gen: Any  # torch.Generator
    out: list[int] = field(default_factory=list)
    done: bool = False
    finish: str = "length"
    lps: list[dict[str, float]] | None = None
    rx: Any = None  # regex compilata
    rtext: str = ""  # concatenazione dei pezzi di token (per il matching regex)
    hidden: np.ndarray | None = None
    text: str | None = None
    n_comp: int | None = None  # se settato, sovrascrive len(out) (scoring di choice)


class _TokenStrings:
    """Stringa di ogni token (con la stessa convenzione di spazi del decode in contesto) e trie dei token."""

    def __init__(self, tok: Any, vocab_size: int):
        specials = set(tok.all_special_ids)
        anchor_ids = tok.encode("a", add_special_tokens=False)
        anchor = anchor_ids[0]
        base = tok.decode([anchor], clean_up_tokenization_spaces=False)
        decoded = tok.batch_decode([[anchor, i] for i in range(vocab_size)], clean_up_tokenization_spaces=False)
        self.pieces: list[str | None] = [None] * vocab_size
        self.trie: dict = {}
        for i, s in enumerate(decoded):
            if i in specials or not s.startswith(base):
                continue
            piece = s[len(base) :]
            if not piece or "�" in piece:
                continue
            self.pieces[i] = piece
            node = self.trie
            for ch in piece:
                node = node.setdefault(ch, {})
            node.setdefault(None, []).append(i)  # type: ignore[arg-type]


class HFLocalBackend:
    name = "hf_local"

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        *,
        model_path: str | None = None,
        device: str | None = None,
        dtype: Any = None,
        max_batch: int = 16,
        add_bos: bool | None = None,
        default_seed: int = 0,
        mask_cache_size: int = 512,
        context_window: int | None = None,
    ):
        torch = _need_torch()
        self.torch = torch
        if model is None:
            if not model_path:
                raise ValueError("serve model oppure model_path")
            from transformers import AutoModelForCausalLM, AutoTokenizer

            kw: dict[str, Any] = {}
            if dtype is not None:
                kw["dtype"] = dtype
            model = AutoModelForCausalLM.from_pretrained(model_path, **kw)
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_path)
        if tokenizer is None:
            raise ValueError("tokenizer mancante")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.tok = tokenizer
        self.max_batch = max_batch
        self.default_seed = default_seed
        self.add_bos = (tokenizer.bos_token_id is not None) if add_bos is None else add_bos
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        self.eos_id = tokenizer.eos_token_id
        cfg = self.model.config
        self.num_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)))
        self.hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 0)))
        self.vocab_size = int(self.model.get_input_embeddings().weight.shape[0])
        ctx = context_window or getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None) or 2048
        self._is_peft = hasattr(self.model, "peft_config")
        import inspect

        fwd = self.model.forward if not self._is_peft else self.model.get_base_model().forward
        params = inspect.signature(fwd).parameters
        self._keep_arg = "logits_to_keep" in params
        # transformers >= 5.x rinomina past_key_values -> cache (il vecchio nome è deprecato)
        self._past_arg = "cache" if "cache" in params else "past_key_values"
        self.meter = UsageMeter()
        self._lock = threading.Lock()
        self._ts: _TokenStrings | None = None
        self._masks: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._mask_cache_size = mask_cache_size
        self._rx_cache: dict[str, Any] = {}
        self.capabilities = Capabilities(
            guided_regex=True,
            guided_choice=True,
            logprobs=True,
            lora=True,
            prefix_cache=False,
            soft_tokens=True,
            hidden_capture=True,
            max_concurrency=max_batch,
            context_window=int(ctx),
        )

    # ------------------------------------------------------------ utility ----
    def encode(self, text: str) -> list[int]:
        """Token del prompt come li vede il modello (con BOS se previsto). Gli indici di
        ``soft_positions``/``capture_positions`` si riferiscono a questa lista."""
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.add_bos and self.tok.bos_token_id is not None:
            ids = [self.tok.bos_token_id] + list(ids)
        return list(ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def adapters(self) -> list[str]:
        return list(self.model.peft_config.keys()) if self._is_peft else []

    def load_adapter(self, name: str, path: str) -> None:
        """Carica un adapter LoRA da disco con il nome dato (richiede peft)."""
        from peft import PeftModel

        with self._lock:
            if self._is_peft:
                self.model.load_adapter(path, adapter_name=name)
            else:
                self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name).to(self.device).eval()
                self._is_peft = True

    @contextlib.contextmanager
    def _adapter(self, name: str | None):
        if not self._is_peft:
            yield
            return
        if name is None:
            with self.model.disable_adapter():
                yield
        else:
            self.model.set_adapter(name)
            yield

    def _gen(self, req: GenRequest) -> Any:
        g = self.torch.Generator(device="cpu")
        seed = req.seed if req.seed is not None else (self.default_seed * 1_000_003 + zlib.crc32(req.request_id.encode())) & 0x7FFFFFFF
        g.manual_seed(int(seed))
        return g

    # ------------------------------------------------------ input building ----
    def _make_inputs(self, rows_ids: list[list[int]], softs: list[Any]) -> dict[str, Any]:
        """Padding a sinistra, position_ids e (se servono) inputs_embeds con i vettori soft."""
        torch = self.torch
        B = len(rows_ids)
        L = max(len(x) for x in rows_ids)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        pads = []
        for i, x in enumerate(rows_ids):
            pad = L - len(x)
            pads.append(pad)
            ids[i, pad:] = torch.tensor(x, dtype=torch.long)
            mask[i, pad:] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        ids, mask, pos = ids.to(self.device), mask.to(self.device), pos.to(self.device)
        out: dict[str, Any] = {"attention_mask": mask, "position_ids": pos, "pads": pads, "L": L}
        if any(s is not None for s in softs):
            with torch.inference_mode():
                emb = self.model.get_input_embeddings()(ids)
                for i, s in enumerate(softs):
                    if s is None:
                        continue
                    vecs, positions = s
                    idx = torch.tensor([pads[i] + p for p in positions], dtype=torch.long, device=self.device)
                    emb[i, idx] = vecs.to(device=self.device, dtype=emb.dtype)
            out["inputs_embeds"] = emb
        else:
            out["input_ids"] = ids
        return out

    def _prep_soft(self, r: GenRequest, n_prompt: int) -> tuple[Any, list[int]] | None:
        if r.soft_tokens is None:
            if r.soft_positions:
                raise ValueError("soft_positions senza soft_tokens")
            return None
        torch = self.torch
        v = torch.as_tensor(np.asarray(r.soft_tokens), dtype=torch.float32)
        if v.ndim != 2 or v.shape[1] != self.hidden_size:
            raise ValueError(f"soft_tokens deve essere [n,{self.hidden_size}], ricevuto {tuple(v.shape)}")
        pos = list(r.soft_positions)
        if len(pos) != v.shape[0]:
            raise ValueError("soft_positions e soft_tokens hanno lunghezze diverse")
        norm = []
        for p in pos:
            q = p + n_prompt if p < 0 else p
            if not 0 <= q < n_prompt:
                raise ValueError(f"soft position {p} fuori dal prompt ({n_prompt} token)")
            norm.append(q)
        if len(set(norm)) != len(norm):
            raise ValueError("soft_positions duplicate")
        return v, norm

    def _capture(self, r: GenRequest, n_prompt: int) -> list[int] | None:
        if r.capture_layer is None:
            return None
        if not 0 <= r.capture_layer <= self.num_layers:
            raise ValueError(f"capture_layer {r.capture_layer} fuori da [0,{self.num_layers}]")
        pos = list(r.capture_positions) or [n_prompt - 1]
        norm = []
        for p in pos:
            q = p + n_prompt if p < 0 else p
            if not 0 <= q < n_prompt:
                raise ValueError(f"capture position {p} fuori dal prompt ({n_prompt} token)")
            norm.append(q)
        return norm

    # --------------------------------------------------------------- forward ----
    def _fwd(self, inputs: dict[str, Any], past: Any = None, keep: int | None = 1, hidden: bool = False) -> Any:
        torch = self.torch
        kw: dict[str, Any] = {k: inputs[k] for k in ("input_ids", "inputs_embeds", "attention_mask", "position_ids") if k in inputs}
        if past is not None:
            kw[self._past_arg] = past
        kw["use_cache"] = True
        if hidden:
            kw["output_hidden_states"] = True
        if keep is not None and self._keep_arg:
            kw["logits_to_keep"] = keep
        with torch.inference_mode():
            return self.model(**kw)

    @staticmethod
    def _cache_of(out: Any) -> Any:
        # transformers >= 5.x espone la cache come ``cache``; ``past_key_values`` è un alias deprecato
        return out["cache"] if "cache" in out.keys() else out.past_key_values

    # -------------------------------------------------------- regex masking ----
    def _token_strings(self) -> _TokenStrings:
        if self._ts is None:
            self._ts = _TokenStrings(self.tok, self.vocab_size)
        return self._ts

    def _compile(self, pattern: str) -> Any:
        rx = self._rx_cache.get(pattern)
        if rx is None:
            try:
                import regex
            except ImportError as e:  # pragma: no cover
                raise ImportError("il vincolo regex richiede il modulo 'regex' (pip install regex)") from e
            rx = regex.compile(pattern, regex.DOTALL)
            self._rx_cache[pattern] = rx
        return rx

    def _regex_mask(self, pattern: str, rx: Any, prefix: str) -> Any:
        """Maschera booleana [V] dei token che mantengono ``prefix + token`` un prefisso di match."""
        key = (pattern, prefix)
        m = self._masks.get(key)
        if m is not None:
            self._masks.move_to_end(key)
            return m
        ts = self._token_strings()
        mask = np.zeros(self.vocab_size, dtype=bool)
        stack: list[tuple[dict, str]] = [(ts.trie, "")]
        while stack:
            node, acc = stack.pop()
            for ch, child in node.items():
                if ch is None:
                    continue
                s = acc + ch
                if rx.fullmatch(prefix + s, partial=True) is None:
                    continue
                ids = child.get(None)
                if ids:
                    mask[ids] = True
                stack.append((child, s))
        self._masks[key] = mask
        while len(self._masks) > self._mask_cache_size:
            self._masks.popitem(last=False)
        return mask

    # -------------------------------------------------------------- sampling ----
    def _pick(self, logits: Any, row: _Row) -> int | None:
        """Sceglie il prossimo token per ``row`` da ``logits`` [V]; None = fine (nessun token valido)."""
        torch = self.torch
        r = row.req
        raw = logits
        if r.logprobs > 0:
            lsm = torch.log_softmax(raw, dim=-1)
            top = torch.topk(lsm, min(r.logprobs, lsm.shape[-1]))
            row.lps = row.lps if row.lps is not None else []
            row.lps.append({self._tok_label(int(i)): float(v) for v, i in zip(top.values.tolist(), top.indices.tolist())})
        if row.rx is not None:
            mask = self._regex_mask(r.constraint.pattern, row.rx, row.rtext).copy()  # type: ignore[union-attr]
            complete = row.rx.fullmatch(row.rtext) is not None
            if complete and self.eos_id is not None and self.eos_id < self.vocab_size:
                mask[self.eos_id] = True
            if not mask.any():
                return None
            logits = logits.masked_fill(~torch.as_tensor(mask, device=logits.device), float("-inf"))
        if r.temperature <= 1e-6:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits / r.temperature, dim=-1).cpu()
        if r.top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            drop = cum - sp > r.top_p
            sp = sp.masked_fill(drop, 0.0)
            sp = sp / sp.sum()
            j = int(torch.multinomial(sp, 1, generator=row.gen).item())
            return int(si[j].item())
        return int(torch.multinomial(probs, 1, generator=row.gen).item())

    def _tok_label(self, i: int) -> str:
        return self.tok.convert_ids_to_tokens(i)

    # ------------------------------------------------------- generate (free) ----
    def _run_generation(self, rows: list[_Row], softs: list[Any], captures: list[list[int] | None]) -> None:
        torch = self.torch
        inputs = self._make_inputs([r.ids for r in rows], softs)
        need_hidden = any(c is not None for c in captures)
        out = self._fwd(inputs, keep=1, hidden=need_hidden)
        if need_hidden:
            for i, (row, cap) in enumerate(zip(rows, captures)):
                if cap is None:
                    continue
                hs = out.hidden_states[row.req.capture_layer]
                idx = torch.tensor([inputs["pads"][i] + p for p in cap], device=hs.device)
                row.hidden = hs[i, idx].to(torch.float16).cpu().numpy()
        past = self._cache_of(out)
        logits = out.logits[:, -1, :].float()
        mask = inputs["attention_mask"]
        pos_next = inputs["position_ids"][:, -1] + 1
        max_new = max(r.req.max_tokens for r in rows)
        for r in rows:
            if r.req.max_tokens <= 0:
                r.done, r.finish = True, "length"
        for step in range(max_new):
            nxt = []
            for i, row in enumerate(rows):
                if row.done:
                    nxt.append(self.pad_id)
                    continue
                t = self._pick(logits[i], row)
                if t is None:
                    row.done, row.finish = True, "stop"
                    nxt.append(self.pad_id)
                    continue
                if self.eos_id is not None and t == self.eos_id:
                    row.done, row.finish = True, "stop"
                    nxt.append(self.pad_id)
                    continue
                row.out.append(t)
                if row.rx is not None:
                    piece = self._token_strings().pieces[t]
                    row.rtext += piece or ""
                nxt.append(t)
                if row.req.stop:
                    txt = self.decode(row.out)
                    cut = min((txt.find(s) for s in row.req.stop if s and s in txt), default=-1)
                    if cut >= 0:
                        row.text = txt[:cut]
                        row.done, row.finish = True, "stop"
                        continue
                if len(row.out) >= row.req.max_tokens:
                    row.done, row.finish = True, "length"
            if all(r.done for r in rows):
                break
            tok = torch.tensor(nxt, dtype=torch.long, device=self.device)[:, None]
            mask = torch.cat([mask, torch.ones((len(rows), 1), dtype=mask.dtype, device=mask.device)], dim=1)
            o = self._fwd({"input_ids": tok, "attention_mask": mask, "position_ids": pos_next[:, None]}, past=past, keep=1)
            past = self._cache_of(o)
            logits = o.logits[:, -1, :].float()
            pos_next = pos_next + 1
        for row in rows:
            if row.text is None:
                row.text = self.decode(row.out)

    # ------------------------------------------------------- choice scoring ----
    def _run_choice(self, rows: list[_Row], softs: list[Any], captures: list[list[int] | None]) -> None:
        torch = self.torch
        flat: list[tuple[int, int, list[int]]] = []  # (row_i, cand_i, cand_ids)
        for ri, row in enumerate(rows):
            cands = row.req.constraint.choices  # type: ignore[union-attr]
            base_text = row.req.prompt
            for ci, c in enumerate(cands):
                full = self.encode(base_text + c)
                if full[: len(row.ids)] == row.ids and len(full) > len(row.ids):
                    cid = full[len(row.ids) :]
                else:
                    cid = list(self.tok.encode(c, add_special_tokens=False))
                if not cid:
                    raise ValueError(f"candidata vuota dopo tokenizzazione: {c!r}")
                flat.append((ri, ci, cid))
        scores: dict[tuple[int, int], tuple[float, list[dict[str, float]]]] = {}
        need_hidden = any(c is not None for c in captures)
        for s in range(0, len(flat), self.max_batch):
            chunk = flat[s : s + self.max_batch]
            seqs = [rows[ri].ids + cid for ri, _, cid in chunk]
            ch_softs = [softs[ri] for ri, _, _ in chunk]
            inputs = self._make_inputs(seqs, ch_softs)
            m = max(len(cid) for _, _, cid in chunk)
            hid = need_hidden and any(captures[ri] is not None and ci == 0 for ri, ci, _ in chunk)
            out = self._fwd(inputs, keep=m + 1, hidden=hid)
            lg = out.logits.float()
            if lg.shape[1] > m + 1:
                lg = lg[:, -(m + 1) :, :]
            lsm = torch.log_softmax(lg, dim=-1)  # [B, k, V]; k = min(L, m+1)
            k = lsm.shape[1]
            for bi, (ri, ci, cid) in enumerate(chunk):
                n = len(cid)
                # logits all'indice j (da destra) predicono il token successivo: il token cid[t] è predetto da lsm[k-1-n+t]
                sc = 0.0
                per_tok = []
                for t, tid in enumerate(cid):
                    lp = lsm[bi, k - 1 - n + t]
                    v = float(lp[tid])
                    sc += v
                    if rows[ri].req.logprobs > 0:
                        top = torch.topk(lp, min(rows[ri].req.logprobs, lp.shape[-1]))
                        d = {self._tok_label(int(i)): float(x) for x, i in zip(top.values.tolist(), top.indices.tolist())}
                        d.setdefault(self._tok_label(tid), v)
                        per_tok.append(d)
                scores[(ri, ci)] = (sc, per_tok)
                cap = captures[ri]
                if hid and cap is not None and ci == 0 and rows[ri].hidden is None:
                    hs = out.hidden_states[rows[ri].req.capture_layer]
                    idx = torch.tensor([inputs["pads"][bi] + p for p in cap], device=hs.device)
                    rows[ri].hidden = hs[bi, idx].to(torch.float16).cpu().numpy()
        for ri, row in enumerate(rows):
            cands = row.req.constraint.choices  # type: ignore[union-attr]
            sc = torch.tensor([scores[(ri, ci)][0] for ci in range(len(cands))], dtype=torch.float64)
            if row.req.temperature <= 1e-6:
                ci = int(torch.argmax(sc).item())
            else:
                p = torch.softmax(sc / row.req.temperature, dim=-1)
                ci = int(torch.multinomial(p, 1, generator=row.gen).item())
            row.text = cands[ci]
            row.finish = "stop"
            n_tok = next(len(cid) for rj, cj, cid in flat if rj == ri and cj == ci)
            row.n_comp = n_tok
            row.lps = scores[(ri, ci)][1] if row.req.logprobs > 0 else None

    # ------------------------------------------------------------- public ----
    def generate_batch(self, requests: Sequence[GenRequest]) -> list[GenResult]:
        if not requests:
            return []
        with self._lock:
            t0 = time.perf_counter()
            results: list[GenResult | None] = [None] * len(requests)
            groups: dict[tuple[str | None, str], list[_Row]] = {}
            softs: dict[int, Any] = {}
            caps: dict[int, list[int] | None] = {}
            for i, r in enumerate(requests):
                try:
                    if r.lora is not None and r.lora not in self.adapters():
                        raise ValueError(f"adapter sconosciuto: {r.lora!r}")
                    ids = self.encode(r.prompt)
                    if not ids:
                        raise ValueError("prompt vuoto")
                    if len(ids) + max(0, r.max_tokens) > self.capabilities.context_window:
                        raise ValueError(f"prompt+max_tokens ({len(ids)}+{r.max_tokens}) oltre la finestra {self.capabilities.context_window}")
                    softs[i] = self._prep_soft(r, len(ids))
                    caps[i] = self._capture(r, len(ids))
                    row = _Row(idx=i, req=r, ids=ids, gen=self._gen(r))
                    if r.constraint is not None and r.constraint.kind == "regex":
                        row.rx = self._compile(r.constraint.pattern)  # type: ignore[arg-type]
                    kind = "choice" if (r.constraint is not None and r.constraint.kind == "choice") else "free"
                    groups.setdefault((r.lora, kind), []).append(row)
                except Exception as e:  # noqa: BLE001
                    results[i] = GenResult(request_id=r.request_id, finish_reason="error", error=f"{type(e).__name__}: {e}")
            for (lora, kind), rows in groups.items():
                rows.sort(key=lambda x: len(x.ids))
                chunk_n = self.max_batch if kind == "free" else max(1, self.max_batch // max(1, max(len(x.req.constraint.choices) for x in rows)))  # type: ignore[union-attr]
                for s in range(0, len(rows), chunk_n):
                    chunk = rows[s : s + chunk_n]
                    try:
                        with self._adapter(lora):
                            runner = self._run_generation if kind == "free" else self._run_choice
                            runner(chunk, [softs[x.idx] for x in chunk], [caps[x.idx] for x in chunk])
                        for x in chunk:
                            results[x.idx] = GenResult(
                                request_id=x.req.request_id,
                                text=x.text or "",
                                finish_reason=x.finish,
                                prompt_tokens=len(x.ids),
                                completion_tokens=x.n_comp if x.n_comp is not None else len(x.out),
                                token_logprobs=x.lps,
                                hidden=x.hidden,
                            )
                    except Exception as e:  # noqa: BLE001
                        for x in chunk:
                            results[x.idx] = GenResult(request_id=x.req.request_id, finish_reason="error", error=f"{type(e).__name__}: {e}")
            dt = time.perf_counter() - t0
            final = [r for r in results if r is not None]
            assert len(final) == len(requests)
            for r in final:
                r.latency_s = dt
                self.meter.add(r)
            self.meter.batches += 1
            return final

    def close(self) -> None:
        self._masks.clear()
        self._rx_cache.clear()


__all__ = ["HFLocalBackend"]
