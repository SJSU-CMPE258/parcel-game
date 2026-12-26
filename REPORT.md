# Parcel game: report on the first GPU experiment

Run on 25 December 2026. One small model, one random seed, development data. This is a trial run, not a paper result.

## 1. Short summary

We built a small game to test whether an AI model remembers and uses something it saw earlier. We trained a small
language model on it in two ways and compared both with the untrained model.

- **Before training**, the model mostly ignored the important clue. It solved 5-8% of the twin pairs.
- **After training**, both methods used the clue almost perfectly when the reading steps were done for the model
  (94-100% of pairs), even at distances they never practised.
- **Only the model that practised whole games could play a whole game** (96-100%). The one that practised only the
  final decision lost that ability (0-9%).
- **We cannot yet answer the paper's main question.** Both methods score close to 100% on the memory test, so it
  cannot show which one is better. The game needs to be harder.

## 2. Objective

AI agents trained by practising live with tools often finish more tasks. There are two possible reasons:

1. **Execution:** they got better at following the steps, such as using the right ticket and the right format.
2. **Evidence use:** they got better at using information they saw earlier.

The paper asks which one it is. The proposal's claim is that live practice improves execution, not evidence use.

This experiment was a small first step: build the game, train a small model on it, and see whether the whole setup works.

## 3. The game

The agent must send parcel **K** to the correct bay.

1. It makes 8 **read** calls. Each needs the ticket returned by the previous one.
2. Each read shows one parcel and its colour, amber or blue. Exactly one read is about K. The other seven are distractions.
3. Only read 8 also shows which colour goes to which bay. This changes from game to game, so it cannot be memorised.
4. The agent then **commits** to bay 1 or bay 2.

The reward is 1 if every step was legal and the bay is right. Otherwise it is 0.

**Twin worlds.** Every game has a twin that is identical except for K's colour, so the correct bay flips. A model that
ignores K gives both twins the same answer, so it gets exactly one right. That is 50% of single games but 0% of pairs.
This is why **pairs solved** is our main score. Random guessing solves about 25% of pairs.

**Delay** is how many reads pass between K's record and the bay list. At delay 7, K appears on the very first read.

## 4. Methodology

### Model

| Item | Value |
|---|---|
| Model | IBM Granite 4.0 350M (`ibm-granite/granite-4.0-350m`), attention only |
| Size | 352 million parameters |
| What we trained | LoRA adapters on the MLP layers: 3.7 million parameters, about 1% (rank 16, alpha 32) |
| What stayed fixed | all original weights |

The proposal uses 3B models. We used the small one from the same family to test the setup cheaply. The hybrid Mamba
version has not been run on the GPU yet.

### Data

There is no outside dataset. The game generates its own worlds from random seeds.

| Use | Amount | Delays |
|---|---|---|
| Training | 1,024 twin pairs per run, each world played 8 times: 16,384 games | 1 and 3 only |
| Testing (development data) | 128 twin pairs at each delay: 256 games per test | 1, 3, 5 and 7 |
| Sealed final test | not used | - |

Training and testing use separate seeds. Delays 5 and 7 were held back to see whether the skill carries over to
distances never practised.

The model sees short instructions and one finished example game before every game (434 tokens). A full game is about 750 tokens.

### The three versions compared

| Name | What it practised |
|---|---|
| **F** (frozen) | nothing; the original model |
| **S** (single-turn) | the 8 reads are done for it; it practises only the final decision |
| **M** (multi-turn) | it plays the whole game itself; every move is trained |

### Training method: GRPO

GRPO is reinforcement learning with a checkable reward. In each round:

1. Take 16 worlds (8 twin pairs) and let the model play each one 8 times: 128 games.
2. A program, not another AI, scores each game 1 or 0.
3. Compare each game with the average of its group of 8. Moves from better games become more likely, and moves from
   worse games become less likely.
4. If all 8 games in a group won, or all lost, that group teaches nothing.

| Setting | Value |
|---|---|
| Rounds | 128 |
| Learning speeds tried | 1e-4 and 1e-5 (the proposal lists 3e-6 and 1e-5) |
| Clip / KL weight | 0.2 / 0.01 |
| Optimizer | AdamW, 2 steps per round, gradient norm limited to 1.0 |
| Loss | averaged within each action, then summed, so the final decision counts equally in S and M |
| Playing during training | temperature 1.0, at most 48 tokens per move |
| Seed | 0; S and M got the same worlds and the same starting point |

### Hardware and time

Half of an NVIDIA A100 (20 GB) on Jetstream2. S took 13 minutes per run and M took 38-39 minutes. With testing, everything took about 2 hours.

## 5. Evaluation

Each model was tested in two ways, always giving its single best guess:

- **Supplied:** the 8 reads are done for it and only the decision is scored. This tests **evidence use**.
- **Live:** it plays the whole game. This needs **execution and evidence use**.

### Checks made before trusting the numbers

- Scripted players give the expected scores: perfect player 512/512 pairs, "always bay 1" 0/512, random about 25%.
- 4,000 twin histories differ only in K's colour.
- Two separate scoring programs rejected all 2,800 cheating or wrong games and accepted all 600 perfect ones.
- On tiny test models, training made winning moves more likely and losing moves less likely, and a stopped run resumed with matching results.

## 6. Results

Twin pairs solved, out of 128. Delays 5 and 7 were never practised.

**Supplied: only the decision counts**

| Model | Delay 1 | Delay 3 | Delay 5 | Delay 7 |
|---|---|---|---|---|
| F, before training | 8 (6%) | 10 (8%) | 6 (5%) | 6 (5%) |
| S, speed 1e-4 | 128 (100%) | 128 (100%) | 128 (100%) | 123 (96%) |
| M, speed 1e-4 | 128 (100%) | 128 (100%) | 128 (100%) | 128 (100%) |
| S, speed 1e-5 | 128 (100%) | 128 (100%) | 128 (100%) | 127 (99%) |
| M, speed 1e-5 | 128 (100%) | 128 (100%) | 128 (100%) | 120 (94%) |

**Live: plays the whole game**

| Model | Delay 1 | Delay 3 | Delay 5 | Delay 7 |
|---|---|---|---|---|
| F, before training | 6 (5%) | 8 (6%) | 8 (6%) | 6 (5%) |
| S, speed 1e-4 | 0 | 0 | 0 | 0 |
| M, speed 1e-4 | 128 (100%) | 128 (100%) | 128 (100%) | 128 (100%) |
| S, speed 1e-5 | 0 | 0 | 11 (9%) | 12 (9%) |
| M, speed 1e-5 | 128 (100%) | 128 (100%) | 128 (100%) | 123 (96%) |

**M minus S at delay 7, in percentage points**

| Test | Speed 1e-4 | Speed 1e-5 |
|---|---|---|
| Supplied (the proposal's main measure) | +3.9 (0.8 to 7.8) | -5.5 (-10.2 to -1.6) |
| Live | +100.0 | +86.7 (80.5 to 92.2) |

Brackets are 95% intervals. They cover only the choice of test pairs, not differences between training runs.

## 7. Analysis

**The untrained model mostly ignored K.** With reads supplied at delay 7, it got exactly one twin right in 108 of 128
pairs, which is what giving the same answer to both twins looks like. It also made real step mistakes: in live play
7-17% of its games ended illegally, nearly all from using a wrong ticket.

**Both methods learned to use K's record.** A shortcut such as "use the record on read 7" would score 0 pairs at delays
3, 5 and 7. S and M scored 94-100% there, so they are not using that shortcut.

**Learning was fast.** Averaged over 5 rounds, games won during training passed 99% from about round 18 (S) and round 12 (M)
at speed 1e-4, and from about rounds 37 and 42 at 1e-5. After that nearly every group was all wins, so there was little left to learn.
About a third of the 128 rounds would have been enough.

**S lost the ability to play a whole game.** At 1e-4, all 1,024 of its live test games ended in an early commit. In the
printed example it made one read, saw K's colour, and committed at once, before the bay list was shown. S was only ever
trained to commit, which probably explains this. We have not tested that explanation.

**So M's live lead has two parts.** At delay 7 and speed 1e-4, M rose from 6 to 128 pairs, and S fell from 6 to 0. Reporting
only "M beats S by 100 points" would hide the second part.

**The supplied gap is not reliable.** It is small and changes direction between the two learning speeds.

## 8. Conclusion

**What this experiment supports, for this one model and seed**

1. The full setup works, from game to training to testing.
2. GRPO can teach a 350M model to use an earlier clue, and the skill carried over to delays it never practised.
3. Practising whole games gave reliable whole-game play. Practising only the decision did not, and it damaged that skill.

**What it does not support**

1. **It does not show whether S or M uses evidence better.** Both are at the ceiling, so no difference could show. The
   pattern fits the proposal's claim (large live gap, small supplied gap) but does not prove it.
2. It says nothing about the 3B models, the hybrid model, or other tasks.

Under the proposal's rule for going to writing (section 8, gate G2), this means: hold the paper and make the task harder.

## 9. Limitations

- One seed. We do not know how much results vary between training runs.
- Development data. Its first few worlds were also used to choose the instructions.
- One small model. Before training it scored 4.7% on supplied delay 7, just under the proposal's 5% floor.
- Both scoring programs have the same author. The proposal asks for an independent one.
- Delay and position change together: a longer delay always means K appears earlier in the game.
- The irrelevant-edit check in the proposal is not built yet.

## 10. Suggested next steps

1. Make the game harder, starting with lookalike parcel names such as K-17 and K-71 (proposal section 4.4).
2. Test both untrained 350M models on it. Aim for 10-80% of supplied pairs at delay 7.
3. Train S and M with three seeds, and always report F beside them.
4. Consider the proposal's extension E1 (live play, but training only the decision) to help explain what M gains from.
5. Move to the 3B models once the small version gives a clear signal.

## Where to find things

`results/lr1e-4` and `results/lr1e-5` hold the scores, training logs and full output with example games. `README.md` explains how to run it.
