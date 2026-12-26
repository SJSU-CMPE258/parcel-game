# Parcel game: small-model tutorial run

A small version of the parcel-routing study: build the game, train a small model on it, see what changed.

**Status: first GPU trial run finished (25 December 2026). One seed, development data. Not a paper result.**

## First results

Granite 350M (attention only), seed 0, 128 training rounds, 128 twin pairs per delay. Twin pairs solved:

| Reads supplied (only the decision) | Delay 1 | Delay 3 | Delay 5 (never practised) | Delay 7 (never practised) |
|---|---|---|---|---|
| F, before training | 8 | 10 | 6 | 6 |
| S, learning speed 1e-4 | 128 | 128 | 128 | 123 |
| M, learning speed 1e-4 | 128 | 128 | 128 | 128 |
| S, learning speed 1e-5 | 128 | 128 | 128 | 127 |
| M, learning speed 1e-5 | 128 | 128 | 128 | 120 |

| Live (plays the whole game) | Delay 1 | Delay 3 | Delay 5 (never practised) | Delay 7 (never practised) |
|---|---|---|---|---|
| F, before training | 6 | 8 | 8 | 6 |
| S, learning speed 1e-4 | 0 | 0 | 0 | 0 |
| M, learning speed 1e-4 | 128 | 128 | 128 | 128 |
| S, learning speed 1e-5 | 0 | 0 | 11 | 12 |
| M, learning speed 1e-5 | 128 | 128 | 128 | 123 |

What this shows, for this one model and seed:

- Both kinds of training taught the model to use K's record, including at delays it never practised.
- Only M can play the whole game. S lost the ability: before training 83-93% of live games reached a legal
  decision, but after S training nearly all of them end in an early commit, made before doing the 8 reads.

What it does not show:

- **It cannot tell whether S or M uses evidence better.** Both are at or near 100% with the reads supplied, so
  there is no room for a difference. The small gaps at delay 7 (+3.9 and -5.5 points) point in opposite directions.
  The proposal says not to go to writing in this case (section 8, gate G2). The task needs to be harder (section 4.4).
- **The live gap is not all M's gain.** Part of it is S getting worse than the untrained model.
- One seed cannot show how much results vary between training runs, and this is development data, not the sealed test.
- Before training, supplied pairs at delay 7 were 6/128 (4.7%), just under the proposal's 5% floor.

Full output, scores and training logs are in `results/`. The trained adapters are not in this repository.

## The game

The agent must send parcel K to the right bay. It makes 8 "read" calls. Each shows one parcel's colour
and a ticket for the next call. One of them is about K. Only read 8 says which colour goes to which bay.
Then the agent picks a bay.

Every world has a twin that differs only in K's colour, so the right bay flips. A model that ignores
K's record can be right in one twin but never both. So we count **pairs solved**.

"Delay" is how many reads pass between seeing K's colour and seeing the bay list. We train on delays 1 and 3
and also test on 5 and 7, which the model never practised.

```bash
python game.py          # play it yourself
python game.py --demo   # watch a perfect player on twin worlds
python check_game.py    # check the rules and both referees
```

## What we compare

| Name | Training |
|---|---|
| F | none, the original model |
| S | the 8 reads are supplied; it practises only the final decision |
| M | it plays the whole game itself |

Each is tested two ways: with the reads **supplied** (does it use the evidence?) and **live** (can it also follow the steps?).

## Run it on a GPU

```bash
bash run_gpu.sh
```

It checks the game, tests the untrained model, trains S and M, tests both, and prints a before/after table.
Everything printed is saved in `out-*/output.txt`. If the job stops, run it again and it resumes.
For three seeds: `SEEDS="0 1 2" bash run_gpu.sh`. For the hybrid model: `MODEL=h-micro-350m bash run_gpu.sh`.

## Files

| File | Job |
|---|---|
| `game.py` | the game and two referees |
| `check_game.py` | checks on the game |
| `check_training.py` | checks that training pushes the right way (CPU, a few minutes) |
| `agent.py` | connects the language model to the game |
| `train.py` | GRPO training for S and M |
| `evaluate.py` | tests a model |
| `report.py` | before/after table |

## Differences from the proposal

- 350M-parameter Granite models instead of 3B.
- One seed and 128 development pairs by default. This is a trial run, not a paper result. The sealed test set is not touched.
- The model sees one finished example game first. Without it, the small model lost every live game on its first move (0 of 24).
- Both referees were written by the same author, so the proposal's independent scorer is still to do.
- The irrelevant-edit check is not implemented.
