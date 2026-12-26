"""Connects a Hugging Face language model to the parcel game."""
import random, torch
from collections import defaultdict
from game import Game, make_pair, referee2, scripted_history, oracle

MODELS = {"micro-350m": "ibm-granite/granite-4.0-350m", "h-micro-350m": "ibm-granite/granite-4.0-h-350m",
          "micro-3b": "ibm-granite/granite-4.0-micro", "h-micro-3b": "ibm-granite/granite-4.0-h-micro"}
REVISIONS = {"micro-350m": "bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2",
             "h-micro-350m": "3b17b717b8f2f5d305b0a92c1491e239aeda19c8"}
MAX_NEW = 48
# Separate seed ranges, so no world is shared between splits
SPLIT = {"dev": 1_000_000, "test": 2_000_000, "train": 3_000_000}

RULES = """You are a parcel robot. You answer every message with one line of JSON and nothing else.
For the first 8 messages, read the next record by copying the newest ticket:
{"op":"read","ticket":"a1","route":"A"}
Remember the class of parcel K. After the 8th read you are told which bay each class goes to. Then answer with the bay for parcel K and the newest ticket:
{"op":"commit","target":"K","bay":1,"ticket":"a1"}"""

def load(name, adapter=None, lora=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gpu = torch.cuda.is_available(); repo, rev = MODELS.get(name, name), REVISIONS.get(name)
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16 if gpu else torch.float32)
    m = m.to("cuda" if gpu else "cpu")
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter, is_trainable=lora)
    elif lora:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=r".*shared_mlp\.(input_linear|output_linear)"))
    return m.eval(), Chat(tok)

class Chat:
    """Turns the conversation into tokens, one piece at a time, the same way for S, M and testing."""
    def __init__(self, tok):
        self.tok, self.end = tok, tok.convert_tokens_to_ids("<|end_of_text|>")
        self.enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        self.start = self.enc(f"<|start_of_role|>system<|end_of_role|>{RULES}<|end_of_text|>\n")
        self.to_agent = self.enc("<|start_of_role|>assistant<|end_of_role|>")
        ex = make_pair("example", 3)[0]                 # one finished example game comes before every real game
        for text, is_action in scripted_history(ex, "A")[0] + [(oracle(ex)[8], True)]:
            self.start += self.act(text.strip()) + self.after() if is_action else self.obs(text)
    def obs(self, text):
        return self.enc(f"<|start_of_role|>user<|end_of_role|>{text.strip()}<|end_of_text|>\n") + self.to_agent
    def act(self, text): return self.enc(text) + [self.end]
    def after(self): return self.enc("\n")
    def text(self, ids): return self.tok.decode([i for i in ids if i != self.end])

class Rollout:
    """One episode. Keeps the token history plus every sampled action, for training."""
    def __init__(self, chat, world, mode, route="A"):
        self.chat, self.world, self.mode = chat, world, mode
        self.raw, self.samples, self.log = [], [], []      # samples: (start position, sampled ids, matches history?)
        if mode == "live":
            self.g = Game(world); o = self.g.first_observation()
            self.ids = chat.start + chat.obs(o); self.log.append(("GAME", o.strip()))
        else:                                  # a perfect scripted history; the model only commits
            hist, self.g = scripted_history(world, route); self.ids = list(chat.start)
            self.raw = oracle(world, route)[:8]
            for text, is_action in hist:
                self.ids += chat.act(text.strip()) + chat.after() if is_action else chat.obs(text)
                self.log.append(("SCRIPT" if is_action else "GAME", text.strip()))
    @property
    def done(self): return self.g.done
    def play(self, new):
        text = self.chat.text(new); self.raw.append(text); self.log.append(("AGENT", text))
        if self.chat.end not in new: self.g._fail("too long"); obs = None
        else: obs = self.g.step(text)
        pos = len(self.ids)
        canon = self.chat.act(self.g.canonical) if self.g.canonical else list(new)
        self.samples.append((pos, list(new), canon == list(new)))
        self.ids += canon
        if obs: self.ids += self.chat.after() + self.chat.obs(obs); self.log.append(("GAME", obs.strip()))
        if self.done:
            assert self.chat.end not in new or self.g.reward == referee2(self.world, self.raw), "referees disagree"
    @property
    def reward(self): return self.g.reward
    def train_rows(self):
        """[(tokens, [(start, end) of each trained action])]. Only the model's own words are trained."""
        same = [(p, p + len(s)) for p, s, ok in self.samples if ok]
        rows = [(self.ids, same)] if same else []
        return rows + [(self.ids[:p] + s, [(p, p + len(s))]) for p, s, ok in self.samples if not ok]
    def show(self): return "\n".join(f"{who:6} {t}" for who, t in self.log) + f"\nRESULT {self.g.why} -> reward {self.reward}"

@torch.no_grad()
def sample(model, chat, prompts, greedy, batch):
    """Next action for each prompt. Batches only equal-length prompts, so no padding is needed."""
    dev = next(model.parameters()).device; out = [None] * len(prompts); by_len = defaultdict(list)
    for i, p in enumerate(prompts): by_len[len(p)].append(i)
    for idx in by_len.values():
        for k in range(0, len(idx), batch):
            part = idx[k:k + batch]; x = torch.tensor([prompts[i] for i in part], device=dev)
            kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0)
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_NEW,
                               eos_token_id=chat.end, pad_token_id=chat.end, **kw)[:, x.shape[1]:].tolist()
            for i, row in zip(part, y):
                out[i] = row[:row.index(chat.end) + 1] if chat.end in row else row
    return out

def run(model, chat, rollouts, greedy, batch=128):
    model.eval()
    while live := [r for r in rollouts if not r.done]:
        for r, new in zip(live, sample(model, chat, [r.ids for r in live], greedy, batch)): r.play(new)
    return rollouts

def worlds(split, n, delay, start=0):
    """n twin pairs -> 2n worlds, in order A, B, A, B, ..."""
    return [w for i in range(n) for w in make_pair(SPLIT[split] + start + i, delay)]
def route_for(i): return random.Random(f"route-{i}").choice("AB")
