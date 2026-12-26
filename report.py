"""Before/after table from results/*.json, in plain words.   python report.py results/"""
import glob, json, os, random, sys
d = sys.argv[1] if len(sys.argv) > 1 else "results"
R = {os.path.basename(f)[:-5]: json.load(open(f))["results"] for f in sorted(glob.glob(f"{d}/*.json"))}
assert R, f"no results in {d}"
pct = lambda c: f"{c['pairs_solved']}/{c['pairs']} ({100*c['pairs_solved']/c['pairs']:.0f}%)"
for mode, what in (("supplied", "Reads done for it: only the decision counts"), ("live", "Plays the whole game itself")):
    print(f"\n{what}. Twin pairs solved (both worlds right):\n{'model':8}" + "".join(f"{'delay '+str(x):>16}" for x in (1, 3, 5, 7)))
    for n, r in R.items(): print(f"{n:8}" + "".join(f"{pct(r[f'{mode}-{x}']) if f'{mode}-{x}' in r else '-':>16}" for x in (1, 3, 5, 7)))
print("\nF = before training, S = practised only the decision, M = practised whole games. Digit = seed."
      "\nTraining used delays 1 and 3. Delays 5 and 7 were never practised."
      "\nGuessing at random solves about 25% of pairs; always choosing the same bay solves 0%.")
rng = random.Random(0)
for s in sorted(n[1:] for n in R if n[0] == "S" and "M" + n[1:] in R):
    for mode in ("supplied", "live"):
        k = f"{mode}-7"
        if k not in R["M"+s] or k not in R["S"+s]: continue
        df = [a - b for a, b in zip(R["M"+s][k]["per_pair"], R["S"+s][k]["per_pair"])]; n = len(df)
        bs = sorted(sum(rng.choices(df, k=n)) / n for _ in range(4000))
        print(f"seed {s}, {mode:8} delay 7: M minus S = {100*sum(df)/n:+.1f} points (95% interval {100*bs[100]:+.1f} to {100*bs[3899]:+.1f}, test-pair noise only)")
