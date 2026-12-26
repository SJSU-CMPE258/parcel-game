"""Test a model. Two tests at four delays:
  supplied: the 8 reads are done for it, only the decision counts (does it USE the evidence?)
  live:     it plays the whole game itself (can it also FOLLOW the steps?)
  python evaluate.py --model micro-350m --pairs 128 --out results/F.json [--adapter runs/M0/adapter]"""
import argparse, json, os, time
from collections import Counter
from agent import *

def evaluate(model, chat, split, pairs, delays=(1, 3, 5, 7), modes=("supplied", "live"), batch=128, show=0):
    res = {}
    for mode in modes:
        for d in delays:
            t = time.time()
            rs = [Rollout(chat, w, mode, route_for(i // 2)) for i, w in enumerate(worlds(split, pairs, d))]
            run(model, chat, rs, greedy=True, batch=batch)
            r = [x.reward for x in rs]; solved = [a & b for a, b in zip(r[::2], r[1::2])]
            res[f"{mode}-{d}"] = dict(single=sum(r), games=len(r), pairs_solved=sum(solved), pairs=pairs, per_pair=solved,
                legal_commit=sum(x.g.legal_commit for x in rs), ended=dict(Counter(x.g.why for x in rs)), seconds=round(time.time() - t, 1))
            c = res[f"{mode}-{d}"]
            print(f"{mode:8} delay {d}: pairs solved {c['pairs_solved']:4}/{pairs}  single games {c['single']:4}/{len(r)}  "
                  f"reached a legal commit {c['legal_commit']:4}/{len(r)}  how games ended {c['ended']}  [{c['seconds']}s]", flush=True)
            for x in rs[:show]: print("\n" + x.show() + "\n", flush=True)
    return res

if __name__ == "__main__":
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--model", default="micro-350m"); a("--adapter"); a("--split", default="dev"); a("--pairs", type=int, default=128)
    a("--delays", type=int, nargs="+", default=[1, 3, 5, 7]); a("--modes", nargs="+", default=["supplied", "live"])
    a("--batch", type=int, default=128); a("--show", type=int, default=0, help="print this many full games per test"); a("--out")
    A = p.parse_args(); m, chat = load(A.model, A.adapter)
    r = evaluate(m, chat, A.split, A.pairs, A.delays, A.modes, A.batch, A.show)
    if A.out:
        os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
        json.dump(dict(args=vars(A), results=r), open(A.out, "w"), indent=1); print("saved", A.out)
