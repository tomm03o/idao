"""Pulsioni innate, esperienza sotto soglia, priore di specie, chiusura per estinzione.

Mondi minimi veri (nessun mock): la logica sotto test è quella usata dal
pre-addestramento filogenetico (``velmind.phylo``) e dai run di vita.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from velmind.core.drives import DriveConfig, drive_reward
from velmind.core.encoding import EncoderConfig
from velmind.core.mind import CoreConfig, CoreMind
from velmind.core.net import NetConfig, state_dict_numpy
from velmind.schema import ActionResult, AgentState, Observation, Percept, StepResult

from _core_worlds import ChoiceWorld, DeathWorld


def _cfg(**kw):
    base = dict(seed=0, share="species", cogmap=False, train_every=8, min_train_steps=8, act_every=1,
                net=NetConfig(d_model=32, d_hidden=32, ff=64, speak=False, listen=False),
                encoder=EncoderConfig(max_percepts=2, max_memory=1, max_heard=1))
    base.update(kw)
    return CoreConfig(**base)


def _obs(repro=None, result=None):
    intero = {"energy": 0.5} if repro is None else {"energy": 0.5, "repro": repro}
    return Observation(0, 0, intero=intero, last_result=result)


# ------------------------------------------------------------ pulsioni
def test_drive_reward_reads_conception_birth_and_larval_care_from_interoception():
    c = DriveConfig(conceive=10.0, birth=7.0, care_per_energy=5.0)
    r, cur, ev = drive_reward(c, None, _obs(0.5))
    assert (r, cur, ev) == (0.0, 0.5, {})  # primo tick: nessun confronto
    assert drive_reward(c, 0.5, _obs(1.0))[0] == 10.0  # femmina: gravida
    assert drive_reward(c, 0.5, _obs(0.25))[2] == {"conceptions": 1.0}  # maschio: pausa
    r, _, ev = drive_reward(c, 1.0, _obs(0.25))
    assert r == 7.0 and ev == {"births": 1.0}  # parto
    assert drive_reward(c, 0.25, _obs(0.5))[0] == 0.0  # fine della pausa: niente
    assert drive_reward(c, 0.0, _obs(0.0))[0] == 0.0  # larva
    fed = ActionResult("intent/feed", True, {"amount": 0.04})
    assert drive_reward(c, 0.5, _obs(0.5, fed), "stage/larva")[0] == pytest.approx(0.2)
    # verso un adulto la cura non conta (exploit del nutrirsi a vicenda)
    assert drive_reward(c, 0.5, _obs(0.5, fed), "stage/adult")[0] == 0.0
    assert drive_reward(c, 0.5, _obs(0.5, ActionResult("intent/feed", False, {"amount": 0.04})), "stage/larva")[0] == 0.0


class ReproWorld(ChoiceWorld):
    """Bandito con un ciclo riproduttivo interocettivo scritto: pronto → gravida → parto."""

    CYCLE = (0.5, 0.5, 1.0, 1.0, 0.25, 0.5)

    def observe(self):
        out = super().observe()
        rep = self.CYCLE[self.tick % len(self.CYCLE)]
        for o in out.values():
            o.intero["repro"] = rep
        return out


def test_drives_are_counted_and_enter_the_return_only_when_enabled():
    seen = {}
    for name, drives in (("on", DriveConfig(conceive=3.0, birth=3.0)), ("off", None)):
        w = ReproWorld(n=2, seed=0)
        m = CoreMind(w, _cfg(drives=drives, train_every=64, min_train_steps=10**9))
        for _ in range(13):
            m.tick()
        ro = m.rollouts[0]
        seen[name] = (dict(m.stats.drives), sum(ro.reward.values()))
    # 13 tick: due cicli completi → 2 concepimenti e 2 parti per agente
    assert seen["on"][0] == {"conceptions": 4.0, "births": 4.0}
    assert seen["off"][0] == {}
    assert seen["on"][1] > seen["off"][1] + 10.0


# ------------------------------------------------------------ esperienza sotto soglia
def test_experience_below_min_train_steps_is_kept_not_discarded():
    w = ChoiceWorld(n=2, seed=0)
    m = CoreMind(w, _cfg(train_every=8, min_train_steps=40))
    for _ in range(9):  # sonno al tick 8: 16 passi < 40
        m.tick()
    assert m.stats.trains == 1 and m.stats.last_train == {}
    assert m.rollouts[0].n_steps() >= 16  # tenuti (prima del fix: buttati)
    for _ in range(16):  # sonni a 16 e 24: al tick 24 i passi sono ≥ 40
        m.tick()
    assert m.stats.last_train.get("steps", 0) >= 40
    assert m.rollouts[0].n_steps() <= 2  # dopo l'aggiornamento la finestra riparte


# ------------------------------------------------------------ priore di specie
class TwoLineageChoice(ChoiceWorld):
    def agent_states(self):
        return {i: AgentState(i, float(i), 0.0, lineage=i % 2) for i in range(self.n)}


COMM = ("say_gate", "say_mu", "listen", "h_meta")


def _split(sd):
    comm = {k: v for k, v in sd.items() if k.split(".")[0] in COMM}
    body = {k: v for k, v in sd.items() if k.split(".")[0] not in COMM}
    return body, comm


def test_prior_seeds_every_lineage_and_resets_only_communication(tmp_path):
    net = NetConfig(d_model=32, d_hidden=32, ff=64, speak=True, listen=True)
    src = CoreMind(TwoLineageChoice(n=4, seed=0), _cfg(net=net, share="species"))
    for _ in range(20):
        src.tick()
    path = str(tmp_path / "prior.pt")
    src.save(path)
    pb, pc = _split(state_dict_numpy(src.nets[0]))

    m = CoreMind(TwoLineageChoice(n=4, seed=1), _cfg(net=net, share="lineage", learn=False, prior=path))
    m.tick()
    assert sorted(m.nets) == [0, 1]
    for k in (0, 1):
        b, cm = _split(state_dict_numpy(m.nets[k]))
        assert all(np.array_equal(b[n], pb[n]) for n in pb)  # il corpo è ereditato
        assert any(not np.array_equal(cm[n], pc[n]) for n in pc)  # la lingua riparte
    c0, c1 = _split(state_dict_numpy(m.nets[0]))[1], _split(state_dict_numpy(m.nets[1]))[1]
    assert any(not np.array_equal(c0[n], c1[n]) for n in c0)  # semi diversi per lignaggio
    assert m.trainer.ret_rms[0].count == src.trainer.ret_rms[0].count  # scala dei ritorni ereditata

    keep = CoreMind(TwoLineageChoice(n=4, seed=1), _cfg(net=net, share="lineage", learn=False, prior=path,
                                                        prior_reset_comm=False))
    keep.tick()
    full = state_dict_numpy(keep.nets[1])
    ref = state_dict_numpy(src.nets[0])
    assert all(np.array_equal(full[n], ref[n]) for n in ref)


def test_prior_must_be_a_single_species_net(tmp_path):
    m = CoreMind(TwoLineageChoice(n=4, seed=0), _cfg(share="lineage"))
    m.tick()
    path = str(tmp_path / "two.pt")
    m.save(path)
    with pytest.raises(ValueError, match="una sola rete"):
        CoreMind(TwoLineageChoice(n=4, seed=0), _cfg(prior=path))


# ------------------------------------------------------------ estinzione
class ExtinctWorld(DeathWorld):
    """Tutti muoiono al tick ``at``, nessun rimpiazzo."""

    def __init__(self, n=4, at=12):
        super().__init__(n)
        self.at = at

    def step(self, outputs, thinking_cost):
        self.tick += 1
        deaths = list(self.alive_ids) if self.tick == self.at else []
        if deaths:
            self.alive_ids = []
        return StepResult(self.tick, deaths=deaths)


def test_flush_terminal_learns_the_last_window_after_extinction():
    w = ExtinctWorld(n=4, at=12)
    m = CoreMind(w, _cfg(train_every=64, min_train_steps=8))
    for _ in range(14):
        m.tick()
    assert not m.rt and m.stats.last_train == {}
    st = m.flush_terminal()
    assert st.get("steps", 0) >= 40 and m.rollouts[0].n_steps() == 0
    # con agenti vivi (troncamento) non si addestra: il bootstrap non è calcolabile
    w2 = ExtinctWorld(n=4, at=10**9)
    m2 = CoreMind(w2, _cfg(train_every=64))
    for _ in range(5):
        m2.tick()
    assert m2.flush_terminal() == {}


# ------------------------------------------------------------ fusione FedAvg (phylo parallelo)
def test_merge_states_weighted_average_of_weights_adam_and_return_scale():
    from velmind.phylo import _pack, _unpack, merge_states

    sts = []
    for seed in (0, 1):
        m = CoreMind(ChoiceWorld(n=4, seed=seed), _cfg(seed=seed, train_every=8, min_train_steps=8))
        for _ in range(17):
            m.tick()
        sts.append(_unpack(_pack(m.state_dict())))  # andata e ritorno come tra processi
    out = merge_states(sts, [1.0, 3.0])
    for n, v in out["nets"][0].items():
        exp = 0.25 * sts[0]["nets"][0][n].astype(np.float64) + 0.75 * sts[1]["nets"][0][n].astype(np.float64)
        assert np.allclose(v, exp, atol=1e-6), n
    o, a0, a1 = out["opts"][0]["state"][0], sts[0]["opts"][0]["state"][0], sts[1]["opts"][0]["state"][0]
    assert torch.allclose(o["exp_avg_sq"], 0.25 * a0["exp_avg_sq"] + 0.75 * a1["exp_avg_sq"], atol=1e-7)
    r0, r1, r = sts[0]["ret_rms"][0], sts[1]["ret_rms"][0], out["ret_rms"][0]
    assert r["count"] == pytest.approx(r0["count"] + r1["count"])
    # la varianza unita include lo scarto tra le medie
    assert r["var"] >= min(r0["var"], r1["var"]) - 1e-9
    m2 = CoreMind(ChoiceWorld(n=4, seed=2), _cfg(seed=2))
    m2.load(out)  # lo stato fuso si carica in una mente nuova
    m2.tick()


# ------------------------------------------------------------ fitness inclusiva
class KinWorld(ChoiceWorld):
    """Dolore fisso per agente (0,1·i), lignaggio i % 2; un agente muore al tick ``kill_at``."""

    def __init__(self, n=4, kill_at=None):
        super().__init__(n=n, seed=0)
        self.kill_at = kill_at
        self.dead = set()

    def agent_states(self):
        return {i: AgentState(i, float(i), 0.0, lineage=i % 2) for i in range(self.n) if i not in self.dead}

    def observe(self):
        return {i: Observation(i, self.tick, intero={"energy": 0.5}, pain=0.1 * i,
                               percepts=[Percept("chem", "cue/a", 1.0, 0.0, 1.0)])
                for i in range(self.n) if i not in self.dead}

    def step(self, outputs, thinking_cost):
        self.tick += 1
        deaths = []
        if self.kill_at is not None and self.tick == self.kill_at:
            deaths = [3]
            self.dead.add(3)
        return StepResult(self.tick, deaths=deaths)


def test_kin_weight_adds_mean_reward_of_same_lineage_others_and_kin_death_cost():
    from velmind.core.ppo import PPOConfig

    cfg = dict(train_every=64, min_train_steps=10**9, act_every=1, ppo=PPOConfig(gamma=0.9, death_pain=1.0))
    m = CoreMind(KinWorld(n=4), _cfg(kin_weight=0.5, **cfg))
    for _ in range(3):
        m.tick()
    ro = m.rollouts[0]
    first = {aid: ro.reward[lst[0]] for aid, lst in ro.where.items()}
    # agente 0 (lignaggio 0, compagno = agente 2 con dolore 0,2): -0 + 0,5·(-0,2)
    assert first[0] == pytest.approx(-0.1)
    assert first[1] == pytest.approx(-0.1 + 0.5 * -0.3)
    assert first[2] == pytest.approx(-0.2 + 0.5 * -0.0)
    # la morte del 3 (lignaggio 1) costa al solo consanguineo vivo (1) 0,5 × valore della morte
    m2 = CoreMind(KinWorld(n=4, kill_at=2), _cfg(kin_weight=0.5, **cfg))
    for _ in range(4):
        m2.tick()
    ro2 = m2.rollouts[0]
    r1 = [ro2.reward[k] for k in ro2.where[1] if k in ro2.reward]
    r0 = [ro2.reward[k] for k in ro2.where[0] if k in ro2.reward]
    dv = m2.cfg.ppo.death_value
    # nel passo successivo alla morte il consanguineo non c'è più: niente media, solo il costo
    assert min(r1) == pytest.approx(-0.1 + 0.5 * dv, abs=1e-6)
    assert min(r0) > -1.0  # il lignaggio 0 non paga la morte del lignaggio 1
