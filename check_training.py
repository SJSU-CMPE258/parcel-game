"""Does training push the right way? Uses tiny throwaway models, so it runs on a CPU.
Half the games are played perfectly (win), half say "hello" (lose). After training, the winning
moves must be more likely and the losing ones less likely."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""          # always on the CPU
import json, sys, tempfile, torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import agent, train
from agent import *

def score(m, chat, world, mode, texts):
    r = Rollout(chat, world, mode)
    for t in texts: r.play(chat.act(t))
    tot = 0
    for ids, spans in r.train_rows():
        x, att, w, pos = train.collate([dict(ids=ids, spans=spans)], chat.end, "cpu")
        with torch.no_grad(): tot += (train.logprobs(m, x, att, pos)[1] * w).sum().item()
    return tot

for name in ("micro-350m", "h-micro-350m"):
    cfg = AutoConfig.from_pretrained(MODELS[name], revision=REVISIONS[name]); tok = AutoTokenizer.from_pretrained(MODELS[name], revision=REVISIONS[name])
    kinds = (sorted(set(cfg.layer_types)) * 2)[:2]             # one of each kind this model uses
    print(name, "layer kinds:", kinds)
    cfg.update(dict(hidden_size=64, num_hidden_layers=2, layer_types=kinds, num_attention_heads=4, num_key_value_heads=2, shared_intermediate_size=128,
                    intermediate_size=128, mamba_n_heads=4, mamba_d_head=32, mamba_d_state=16, embedding_multiplier=1.0))
    torch.manual_seed(0); d = tempfile.mkdtemp(); AutoModelForCausalLM.from_config(cfg).float().save_pretrained(d); tok.save_pretrained(d)
    chat = Chat(tok)

    # only the model's own words are trained, including when it uses different spacing
    w = make_pair(1, 3)[0]; o = oracle(w); o[2] = o[2].replace(":", ": "); r = Rollout(chat, w, "live")
    for t in o: r.play(chat.act(t))
    got = sorted(chat.text(ids[a:b]) for ids, sp in r.train_rows() for a, b in sp)
    assert got == sorted(o) and r.reward == 1 and len(r.train_rows()) == 2

    def scripted(model, chat, rs, greedy, batch=0):
        for i, r in enumerate(rs):
            acts = oracle(r.world, r.g.route or "A")
            for t in (acts if r.mode == "live" else acts[8:]) if i % 2 else ["hello"]: r.play(chat.act(t))
        return rs
    train.run = scripted
    for arm, mode in (("S", "supplied"), ("M", "live")):
        out = tempfile.mkdtemp(); win = oracle(w) if arm == "M" else oracle(w)[8:]
        m0, _ = load(d); before = score(m0, chat, w, mode, win), score(m0, chat, w, mode, ["hello"])
        def go(n): sys.argv = ["train.py", "--model", d, "--arm", arm, "--pairs", "2", "--group", "4", "--updates", str(n), "--lr", "3e-3", "--save-every", "3", "--out", out]; train.main()
        go(3); go(6)                                          # stop at 3, then resume to 6
        m1, _ = load(d, out + "/adapter"); after = score(m1, chat, w, mode, win), score(m1, chat, w, mode, ["hello"])
        logs = [json.loads(l) for l in open(out + "/log.jsonl")]
        assert len(logs) == 6 and logs[0]["mixed"] == 1 and logs[-1]["kl"] > 0
        whole = tempfile.mkdtemp(); out, keep = whole, out; go(6)      # same run without stopping must match
        l2 = [json.loads(l) for l in open(whole + "/log.jsonl")]
        assert abs(l2[-1]["loss"] - logs[-1]["loss"]) < 1e-3, (l2[-1], logs[-1])
        print(f"OK {name} arm {arm}: winning moves {before[0]:.3f} -> {after[0]:.3f} (up), losing {before[1]:.3f} -> {after[1]:.3f} (down), resume matches")
        assert after[0] > before[0] and after[1] < before[1]
