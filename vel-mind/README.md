# velmind

Livello cognitivo dei Vel: percezione → memoria → decisione LLM → campo di comunicazione → apprendimento generazionale. Architettura e decisioni: [docs/ARCHITETTURA.md](docs/ARCHITETTURA.md).

```bash
pip install -e ".[dev]"          # numpy; per torch: pip install -e ".[torch,dev]"
pytest                            # suite completa (circa 5 minuti su 4 core, richiede torch)
python -m velmind.experiments.coordination --seeds 5 --ticks 1000      # il canale è causale?
```

## Mente su server locale (RTX di casa)

```bash
# vLLM, modello base (non instruct); vedi docs per il flavor
vllm serve <modello> --enable-prefix-caching
python -m velmind.bench --base-url http://localhost:8000 --model <modello> --concurrency 1,8,32,128 \
    --shared-prefix-tokens 600 --tail-tokens 80 --constraint regex --agents 1000 --k 12 --ticks-per-sec 1
```

Backend: `backends.openai_compat.OpenAICompatBackend` (vLLM, llama.cpp, Ollama, LM Studio, OpenAI), `backends.anthropic_api.AnthropicBackend` (solo confronti: modelli instruct), `backends.hf_local.HFLocalBackend` (in-process, soft token, attivazioni, LoRA).

## Moduli

| Modulo | Ruolo |
| --- | --- |
| `schema` | contratto mondo↔mente (`World`, `Observation`, `ActionSpace`, …) |
| `lexicon`, `render`, `actioncodec`, `prompt`, `memory` | lingua inventata, resa, grammatica di decisione, prompt, memoria |
| `scheduler`, `population` | quando pensare, ciclo di popolazione, costo di pensare, controlli causali |
| `field`, `utterance` | canale di campo fisico e codec parola↔frame |
| `heads/` | teste di parola/ascolto, canale differenziabile, giochi referenziali, sonde (PyTorch) |
| `learning/` | corpus cumulativo, grounding, sonno LoRA per lignaggio, ricombinazione adapter, generazioni |
| `toyworld`, `baselines`, `experiments/` | mondo di coordinamento, politiche pavimento/tetto, esperimenti |
