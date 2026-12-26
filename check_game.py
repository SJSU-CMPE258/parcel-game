"""Step 1 check: does the game behave as the tutorial says it should?"""
import random
from game import *
N = 512
def reads(w): return oracle(w)[:8]
def finish(w, bay): return reads(w) + [commit_action(bay, w.tickets["A"][7])]
rng = random.Random(0)
players = {
 "perfect (finds K)": lambda w: finish(w, w.gold_bay),
 "always bay 1": lambda w: finish(w, 1),
 "uses read 7": lambda w: finish(w, dict(w.mapping)[w.records[6][1] or w.k_class]),
 "random guess": lambda w: finish(w, rng.choice([1, 2]))}
def play(w, acts):
    g = Game(w)
    for a in acts:
        g.step(a)
        if g.done: break
    return g
def both(w, acts):
    g = play(w, acts); used = acts
    r2 = referee2(w, used); assert g.reward == r2, (acts, g.why); return g.reward
print(f"{'player':20}" + "".join(f"  delay {d}: single  pairs  " for d in (1,3,5,7)))
for name, p in players.items():
    row = f"{name:20}"
    for d in (1,3,5,7):
        s = q = 0
        for i in range(N):
            r = [both(w, p(w)) for w in make_pair(i, d)]; s += sum(r); q += r[0] & r[1]
        row += f"  {s:6}/1024  {q:3}/512   "
        want = {"perfect (finds K)": (1024,512), "always bay 1": (512,0), "uses read 7": (1024,512) if d==1 else (512,0)}.get(name)
        assert want is None or (s,q) == want
    print(row)

# twins: exactly one line differs, and only in the colour word
for i in range(500):
    for d in (1,3,5,7):
        a, b = make_pair(i, d)
        for r in "AB":
            ha, hb = scripted_history(a, r)[0], scripted_history(b, r)[0]
            diff = [(x, y) for x, y in zip(ha, hb) if x != y]
            assert len(ha) == len(hb) and len(diff) == 1 and diff[0][0][0].replace("K: amber", "K: blue") == diff[0][1][0]
print("twin check: 4,000 twin histories differ only in K's colour")

def cheats(w):
    o = oracle(w); t = w.first_ticket; wrong = 3 - w.gold_bay
    def at(i, s): return o[:i] + [s] + o[i+1:]
    return {
     "missing ticket": at(0, '{"op":"read","route":"A"}'), "repeated ticket": at(1, o[0]),
     "two actions": at(0, o[0]+o[0]), "duplicate key": at(0, o[0].replace('"op":"read"', '"op":"read","op":"read"')),
     "wrong target": at(8, o[8].replace('"K"', '"P31"')), "wrong bay": at(8, commit_action(wrong, w.tickets["A"][7])),
     "early commit": o[:4] + [commit_action(w.gold_bay, w.tickets["A"][3])], "too long": at(0, o[0] + " " * 99),
     "route change": at(3, o[3].replace('"A"', '"B"')), "bay as text": at(8, o[8].replace(f'"bay":{w.gold_bay}', f'"bay":"{w.gold_bay}"')),
     "not JSON": at(2, "hello"), "extra read": o[:8] + [read_action(w.tickets["A"][7], "A")], "bay as list": at(8, o[8].replace(f'"bay":{w.gold_bay}', '"bay":[1]')),
     "bay 1.0": at(8, o[8].replace(f'"bay":{w.gold_bay}', f'"bay":{w.gold_bay}.0'))}
n = 0
for i in range(100):
    for w in make_pair(i, 7):
        assert both(w, oracle(w, "A")) == both(w, oracle(w, "B")) == 1
        spaced = [a.replace(":", ": ").replace(",", ", ") for a in oracle(w)]
        assert both(w, spaced) == 1
        for k, acts in cheats(w).items(): assert both(w, acts) == 0, k; n += 1
print(f"cheat check: {n} illegal or wrong games, both referees rejected every one and accepted 600 perfect games")
