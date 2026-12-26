"""Train with GRPO: play each world 8 times, then make the moves of better-than-average games more
likely and those of worse-than-average games less likely.
  --arm S   the 8 reads are supplied; the model only practises the final decision
  --arm M   the model plays the whole game itself; every move it makes is trained
  python train.py --arm M --seed 0 --updates 128 --out runs/M0        (run again to resume)"""
import argparse, json, os, random, statistics, time
import torch
from agent import *

def advantages(r):
    m, s = statistics.mean(r), statistics.pstdev(r); return [(x - m) / (s + 1e-6) for x in r]

def collate(rows, pad, dev):
    n = max(len(r["ids"]) for r in rows); x = torch.full((len(rows), n), pad); att = torch.zeros_like(x)
    w = torch.zeros(len(rows), n, dtype=torch.float32)       # weight of each token = 1 / length of its action
    for i, r in enumerate(rows):
        x[i, :len(r["ids"])] = torch.tensor(r["ids"]); att[i, :len(r["ids"])] = 1
        for a, b in r["spans"]: w[i, a:b] = 1 / (b - a)
    pos = torch.nonzero(w.sum(0) > 0).squeeze(1)              # only these positions need predictions
    return x.to(dev), att.to(dev), w[:, pos].to(dev), pos.to(dev)

def logprobs(model, x, att, pos):
    lp = torch.log_softmax(model(input_ids=x, attention_mask=att, logits_to_keep=pos - 1, use_cache=False).logits.float(), -1)
    return lp, lp.gather(-1, x[:, pos].unsqueeze(-1)).squeeze(-1)

def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--model", default="micro-350m"); a("--arm", choices=["S", "M"], required=True); a("--seed", type=int, default=0)
    a("--updates", type=int, default=128); a("--pairs", type=int, default=8); a("--group", type=int, default=8)
    a("--lr", type=float, default=1e-5); a("--clip", type=float, default=0.2); a("--kl", type=float, default=0.01)
    a("--delays", type=int, nargs="+", default=[1, 3]); a("--micro", type=int, default=16); a("--batch", type=int, default=128)
    a("--save-every", type=int, default=16); a("--out", required=True)
    A = p.parse_args(); os.makedirs(A.out, exist_ok=True); state = f"{A.out}/state.pt"; first = 0
    cfg = {k: v for k, v in vars(A).items() if k not in ("updates", "out", "micro", "batch", "save_every")}
    if os.path.exists(state):
        st = torch.load(state, map_location="cpu"); assert st["cfg"] == cfg, "different settings in this folder"
        first = st["next"]; print(f"resuming at update {first}")
    torch.manual_seed(A.seed)                                 # S and M start from the same numbers
    model, chat = load(A.model, f"{A.out}/adapter" if first else None, lora=True)
    dev = next(model.parameters()).device
    params = [q for q in model.parameters() if q.requires_grad]
    for q in params: q.data = q.data.float()
    opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.0)
    if first: opt.load_state_dict(st["opt"])
    log = open(f"{A.out}/log.jsonl", "a")
    print(f"arm {A.arm}, {sum(q.numel() for q in params)/1e6:.1f}M trained numbers, on {dev}", flush=True)
    for u in range(first, A.updates):
        t0 = time.time(); torch.manual_seed(A.seed * 100_003 + u); rng = random.Random(f"{A.seed}-{u}")
        ws = []                                               # the same worlds for S and M at each seed and update
        for i in range(A.pairs):
            ws += worlds("train", 1, A.delays[i % len(A.delays)], start=A.seed * 10_000_000 + u * A.pairs + i)
        mode = "live" if A.arm == "M" else "supplied"
        rs = [Rollout(chat, w, mode, route_for(f"{A.seed}-{u}-{i//2}")) for i, w in enumerate(ws) for _ in range(A.group)]
        run(model, chat, rs, greedy=False, batch=A.batch); t1 = time.time()
        groups = [rs[i:i + A.group] for i in range(0, len(rs), A.group)]
        for g in groups:
            for r, adv in zip(g, advantages([r.reward for r in g])): r.adv = adv
        mixed = sum(0 < sum(r.reward for r in g) < len(g) for g in groups)
        order = list(rs); rng.shuffle(order); half = (len(order) + 1) // 2; stats = dict(loss=0., kl=0., grad=0.)
        batches = []
        for mb in (order[:half], order[half:]):
            rows = [dict(ids=i, spans=s, adv=r.adv) for r in mb for i, s in r.train_rows()]
            rows.sort(key=lambda r: len(r["ids"])); chunks = [rows[k:k + A.micro] for k in range(0, len(rows), A.micro)]
            for ch in chunks:                                  # probabilities before learning, from the policy that played
                x, att, w, pos = collate(ch, chat.end, dev)
                with torch.no_grad(): old = logprobs(model, x, att, pos)[1]
                for r, o in zip(ch, old): r["old"] = o
            batches.append((len(mb), chunks))
        for n, chunks in batches:
            for ch in chunks:
                x, att, w, pos = collate(ch, chat.end, dev)
                adv = torch.tensor([r["adv"] for r in ch], device=dev).unsqueeze(1); old = torch.stack([r["old"] for r in ch])
                with torch.no_grad(), model.disable_adapter(): ref, _ = logprobs(model, x, att, pos)
                lp, new = logprobs(model, x, att, pos); ratio = (new - old).exp()
                gain = torch.minimum(ratio * adv, ratio.clamp(1 - A.clip, 1 + A.clip) * adv)
                kl = (lp.exp() * (lp - ref)).sum(-1)
                loss = ((-gain + A.kl * kl) * w).sum() / n; loss.backward()
                stats["loss"] += loss.item() / 2; stats["kl"] += (kl * w).sum().item() / n / 2
            stats["grad"] += torch.nn.utils.clip_grad_norm_(params, 1.0).item() / 2
            opt.step(); opt.zero_grad()
        rec = dict(update=u + 1, win=sum(r.reward for r in rs) / len(rs), legal=sum(r.g.legal_commit for r in rs) / len(rs),
                   mixed=mixed / len(groups), **stats, play_s=t1 - t0, learn_s=time.time() - t1)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"update {u+1:3}/{A.updates}  won {rec['win']:5.1%}  reached commit {rec['legal']:5.1%}  groups with something to learn "
              f"{mixed}/{len(groups)}  drift from original {rec['kl']:.4f}  [{rec['play_s']:.0f}s play + {rec['learn_s']:.0f}s learn]", flush=True)
        if (u + 1) % A.save_every == 0 or u + 1 == A.updates:
            model.save_pretrained(f"{A.out}/adapter"); torch.save(dict(cfg=cfg, next=u + 1, opt=opt.state_dict()), state)

if __name__ == "__main__": main()
