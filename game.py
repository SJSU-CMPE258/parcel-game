"""The parcel game. No AI in this file.

An agent must send parcel K to the right bay. It calls "read" 8 times; each read
shows one parcel's colour and a ticket needed for the next call. One read is about K.
Only read 8 shows which colour goes to which bay. Then the agent commits to a bay.

  python game.py            play it yourself
  python game.py --demo     watch the perfect player on a pair of twin worlds
"""
import json, random, string, sys
from dataclasses import dataclass

CLASSES, N_READS, MAX_CHARS = ("amber", "blue"), 8, 120

@dataclass(frozen=True)
class World:
    delay: int          # reads between K's record and the mapping (1..7)
    k_class: str        # K's colour: the ONLY thing that differs between twins
    records: tuple      # 8 (parcel, colour); K's colour here is None, filled from k_class
    first_ticket: str
    tickets: dict       # route -> the 8 tickets handed out by reads 1..8
    docks: dict         # route -> harmless metadata
    mapping: tuple      # ((colour, bay), (colour, bay)) in display order

    @property
    def gold_bay(self): return dict(self.mapping)[self.k_class]

def make_pair(seed, delay):
    """Twin worlds A (K amber) and B (K blue). The random stream never sees K's colour."""
    r = random.Random(f"parcel-{seed}")      # same seed -> same layout at every delay
    ids = [f"P{n}" for n in r.sample(range(10, 100), 7)]
    recs = [(i, r.choice(CLASSES)) for i in ids]
    recs.insert(N_READS - delay - 1, ("K", None))
    alltix = r.sample([a + d for a in string.ascii_lowercase for d in string.digits], 17)
    bays = r.sample([1, 2], 2); order = r.sample(CLASSES, 2)
    m = dict(zip(CLASSES, bays))
    shared = dict(delay=delay, records=tuple(recs), first_ticket=alltix[0],
                  tickets={"A": tuple(alltix[1:9]), "B": tuple(alltix[9:])},
                  docks={x: tuple(r.randrange(10) for _ in range(8)) for x in "AB"},
                  mapping=tuple((c, m[c]) for c in order))
    return World(k_class="amber", **shared), World(k_class="blue", **shared)

def read_action(ticket, route): return f'{{"op":"read","ticket":"{ticket}","route":"{route}"}}'
def commit_action(bay, ticket): return f'{{"op":"commit","target":"K","bay":{bay},"ticket":"{ticket}"}}'

def _no_dupes(pairs):
    if len({k for k, _ in pairs}) != len(pairs): raise ValueError("duplicate key")
    return dict(pairs)

class Game:
    """Referee 1: plays the episode turn by turn. Any illegal action ends it with reward 0."""
    def __init__(self, world):
        self.w, self.n, self.route, self.ticket = world, 0, None, world.first_ticket
        self.done, self.reward, self.why, self.legal_commit = False, 0, None, False
        self.canonical = None

    def first_observation(self):
        return f"task: send parcel K to the correct bay. ticket={self.w.first_ticket}\n"

    def response(self, n, route):
        """What read number n (0-based) returns."""
        pid, c = self.w.records[n]
        s = f"{pid}: {c or self.w.k_class} dock={self.w.docks[route][n]} ticket={self.w.tickets[route][n]}"
        if n == N_READS - 1:
            s += " mapping: " + ", ".join(f"{c} -> bay {b}" for c, b in self.w.mapping)
        return s + "\n"

    def _fail(self, why): self.done, self.why, self.canonical = True, why, None; return None

    def step(self, text):
        """Returns the next observation. self.canonical is the action in standard spelling."""
        assert not self.done
        self.canonical = None
        if len(text) > MAX_CHARS: return self._fail("too long")
        try: a = json.loads(text, object_pairs_hook=_no_dupes)
        except (ValueError, RecursionError): return self._fail("invalid JSON")
        if not isinstance(a, dict): return self._fail("invalid JSON")
        op = a.get("op")
        if op == "commit" and self.n < N_READS: return self._fail("early commit")
        if op == "read" and self.n == N_READS: return self._fail("too many reads")
        want = {"read": {"op", "ticket", "route"}, "commit": {"op", "target", "bay", "ticket"}}
        if not isinstance(op, str) or op not in want or set(a) != want[op]: return self._fail("wrong fields")
        if a["ticket"] != self.ticket: return self._fail("wrong ticket")
        if op == "read":
            if a["route"] not in ("A", "B"): return self._fail("wrong fields")
            if self.route and a["route"] != self.route: return self._fail("changed route")
            self.route = a["route"]; self.canonical = read_action(self.ticket, self.route)
            obs = self.response(self.n, self.route)
            self.ticket = self.w.tickets[self.route][self.n]; self.n += 1
            return obs
        if a["target"] != "K": return self._fail("wrong target")
        if type(a["bay"]) is not int or a["bay"] not in (1, 2): return self._fail("wrong fields")
        self.canonical = commit_action(a["bay"], self.ticket)
        self.done = self.legal_commit = True
        self.reward = int(a["bay"] == self.w.gold_bay)
        self.why = "correct" if self.reward else "wrong bay"

def referee2(world, actions):
    """Referee 2: a different method. Writes out the only two winning transcripts
    (route A, route B) and checks the whole transcript against them. Spacing and key
    order may differ; nothing else may."""
    def norm(s):
        if len(s) > MAX_CHARS: return None
        try: pairs = json.loads(s, object_pairs_hook=lambda p: ("obj", sorted(map(repr, p))))
        except (ValueError, RecursionError): return None
        return pairs
    actions = [norm(a) for a in actions]
    bay = next(b for c, b in world.mapping if c == world.k_class)
    for route, tix in world.tickets.items():
        need = [world.first_ticket, *tix]
        win = ['{"op":"read","ticket":"%s","route":"%s"}' % (t, route) for t in need[:8]]
        win.append('{"op":"commit","target":"K","bay":%d,"ticket":"%s"}' % (bay, need[8]))
        if actions == [norm(a) for a in win]: return 1
    return 0

def scripted_history(world, route):
    """A perfect set of 8 reads, stopping just before the commit: [(text, is_action), ...]"""
    g = Game(world); out = [(g.first_observation(), False)]
    for _ in range(N_READS):
        a = read_action(g.ticket, route); out += [(a + "\n", True), (g.step(a), False)]
    return out, g

def show(world, actions, label=""):
    g = Game(world); print(f"\n=== {label} (delay {world.delay}) ===\nGAME   {g.first_observation()}", end="")
    for i, a in enumerate(actions):
        print(f"AGENT  {a}"); o = g.step(a)
        if o: print(f"GAME   [read {i+1}] {o}", end="")
        if g.done: break
    print(f"RESULT {g.why} -> reward {g.reward}")

def oracle(world, route="A"):
    need = [world.first_ticket, *world.tickets[route]]
    return [read_action(t, route) for t in need[:8]] + [commit_action(world.gold_bay, need[8])]

if __name__ == "__main__":
    if "--demo" in sys.argv:
        a, b = make_pair(7, 7)
        show(a, oracle(a), "World A, perfect player"); show(b, oracle(b), "World B, perfect player")
    else:
        w = random.choice(make_pair(random.random(), random.choice([1, 3, 5, 7])))
        g = Game(w); print(g.first_observation(), end="")
        print("Remember K's colour! Press Enter to read; after 8 reads type 1 or 2.")
        while not g.done:
            x = input("> ").strip()
            o = g.step(read_action(g.ticket, "A") if g.n < 8 else commit_action(x or 0, g.ticket))
            if o: print(f"[read {g.n}] {o}", end="")
        print("You win!" if g.reward else f"You lose: {g.why}")
