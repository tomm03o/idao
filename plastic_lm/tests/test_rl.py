import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from plastic_lm.envs.text_envs import make_env
from plastic_lm.memory import MemoryConfig
from plastic_lm.model import PlasticConfig, PlasticLM
from plastic_lm.rl.ppo import LMPolicy, PPOConfig, PPOTrainer, _reset_rows, commit_transitions, evaluate_policy

TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def small():
    try:
        tok = AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as e:  # pragma: no cover - offline machines
        pytest.skip(f"tokenizer not available: {e}")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      tie_word_embeddings=True)
    base = LlamaForCausalLM(cfg).eval()
    m = PlasticLM(PlasticConfig(base_model=TOKENIZER, memory_layers=(1,),
                                memory=MemoryConfig(n_heads=2, head_dim=8, chunk_size=4), lora_r=2, lora_alpha=4),
                  base=base, tokenizer=tok)
    with torch.no_grad():
        for mem in m.memories.values():
            mem.gain.fill_(1.0)
    return m


@pytest.mark.parametrize("name", ["frozenlake", "cliff", "taxi", "blackjack", "bandit"])
def test_env_protocol(name):
    env = make_env(name, seed=3)
    obs = env.reset()
    assert isinstance(obs, str) and obs
    for _ in range(50):
        nobs, r, term, trunc, info = env.step(0)
        txt = env.transition_text(obs, 0, r, nobs, term or trunc, info)
        assert isinstance(txt, str) and txt
        obs = nobs
        if term or trunc:
            obs = env.reset()


def test_action_words_single_tokens():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    for name in ["frozenlake", "cliff", "taxi", "blackjack", "bandit"]:
        for a in make_env(name).actions:
            assert len(tok(" " + a, add_special_tokens=False).input_ids) == 1, (name, a)


def test_commit_then_reads_are_pure_and_reset_rows(small):
    env = make_env("bandit", seed=0)
    st = small.init_memory(3)
    st = commit_transitions(small, env, ["Round 1: the lever that pays out is the red one.", None,
                                         "Round 1: the blue lever did not pay out."], st)
    for s in st.values():
        assert s.pending == 0  # flushed: policy reads cannot trigger writes
        assert float(s.tokens_written[1]) == 0  # None = nothing written
        assert float(s.tokens_written[0]) > 0
    pol = LMPolicy(small, env)
    seqs = [pol.prompt_ids(env.reset()) for _ in range(3)]
    with torch.no_grad():
        a1, _ = pol(seqs, st)
        a2, _ = pol(seqs, st)
    assert torch.equal(a1, a2)
    st2 = _reset_rows(small, st, [0])
    fresh = small.init_memory(3)
    for k in st:
        assert torch.equal(st2[k].W1[0], fresh[k].W1[0])
        assert torch.equal(st2[k].W1[2], st[k].W1[2])


def test_ppo_first_minibatch_ratio_is_one(small):
    envs = [make_env("bandit", seed=i) for i in range(2)]
    tr = PPOTrainer(small, envs, PPOConfig(n_envs=2, rollout_steps=3, epochs=1, minibatch=6, lr_lora=0.0,
                                           lr_value=0.0, train_layers_from=0))
    buf = tr.rollout()
    # re-evaluate all samples with the stored memory snapshots: must reproduce rollout log-probs
    flat = [(t, e) for t in range(3) for e in range(2)]
    seqs = [buf["seqs"][t][e] for t, e in flat]
    mem = PlasticLM.cat_memory([PlasticLM.select_memory(buf["mem"][t], torch.tensor([e])) for t, e in flat])
    with torch.no_grad():
        logits, _ = tr.policy(seqs, mem)
    lp = torch.log_softmax(logits, -1).gather(1, torch.stack(buf["actions"]).reshape(-1, 1)).squeeze(1)
    assert torch.allclose(lp, torch.stack(buf["logp"]).reshape(-1), atol=1e-4)


def test_evaluate_policy_runs(small):
    r = evaluate_policy(small, lambda s: make_env("bandit", seed=s, rounds=3), n_episodes=2, n_envs=2)
    assert r["episodes"] == 2 and set(r["per_round"]) == {0, 1, 2}
