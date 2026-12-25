# 002 · Who is on the ball?

**Field:** ⚽ Football analytics · **Date:** 2026-12-25 · **Tools:** StatsBomb open data (360), pandas, scikit-learn

**Paper:** [Who Is on the Pitch Matters: Skill-Aware Intention Forecasting from Broadcast Tracking in Soccer](https://arxiv.org/abs/2612.37769)
(arXiv 2612.37769) · their code: [andreyshelopugin/WhoIsOnThePitch](https://github.com/andreyshelopugin/WhoIsOnThePitch)

## The question

Most models that forecast what a player does with the ball treat players as interchangeable: same spot, same
forecast. The paper adds a short description of **who** the player is and finds better forecasts. Does that hold on
open data, with a much simpler model?

## What I built

Every open-play decision on the ball at the **2022 World Cup** that has a 360 frame: **74,520 decisions**, 64 matches,
676 players. Two things to forecast:

1. **Action type:** pass (54,604) / carry of 5 m or more (18,574) / shot (1,342)
2. **Pass height**, for passes: ground / low / high

Two gradient-boosting models, compared on matches they never saw (8-fold, split by match):

| Model | What it sees |
|---|---|
| **scene** | Only the 360 frame: position, distance and angle to goal, nearest opponent, opponents within 5 m and 10 m, opponents and teammates ahead, pressure |
| **scene + player** | The same, plus the player's habits: how often he passes, carries and shoots, how high and how long he passes, how often forward. Built only from training matches, pulled toward the average when we know little about him |

## Result

<img src="results.png" width="760" alt="Log loss: action type 0.647 prior, 0.423 scene, 0.417 scene + player; pass height 0.701, 0.632, 0.624">

| Task | Prior | Scene | Scene + player | Gain |
|---|:-:|:-:|:-:|:-:|
| Action type (log loss) | 0.647 | 0.423 | **0.417** | 1.5% |
| Pass height (log loss) | 0.701 | 0.632 | **0.624** | 1.3% |

The gain grows with how much we know about the player:

<img src="by_player_knowledge.png" width="760" alt="Gain by actions seen: unseen -1.0% and -0.7%, 100+ actions +1.9% and +1.6%">

## What I learned

- **Who is on the ball matters, a little.** Knowing the player helps both tasks, and the more of his actions we have
  seen, the more it helps (up to about 2%). For players we have never seen it helps nothing, as expected: our
  description comes from the tournament itself, while the paper takes it from club seasons and so works even for them.
- **The scene does most of the work.** Where the player is and how close the opponents are take log loss from 0.647
  to 0.423; the player adds the last bit on top.
- **My first version leaked.** Each player's description was built from the same matches the model trained on, so
  the model trusted it too much and got *worse* on new matches. Building it, in training, from the player's *other*
  matches only fixed it (the gain went from 0.4% to 1.5%). The paper fixes a similar leak in broadcast tracking.

## How this differs from the paper

| | Paper | Here |
|---|---|---|
| Data | Broadcast tracking (every player, every frame) | StatsBomb 360 (a snapshot at each event) |
| Player description | Club seasons before the tournament | Other matches of the same tournament |
| Forecasts | Action type, pass receiver, height, end point | Action type and pass height (360 frames carry no player identities, so no receiver) |
| Model | Neural network reading the whole scene | Gradient boosting on 12 hand-made scene features |

## Next

Use club-season stats as the description, as the paper does, and check whether players we have never seen at the
tournament start to benefit too.

## Run it

```bash
pip install -r requirements.txt
python experiments/002-who-is-on-the-ball/experiment.py          # downloads the data once, about 10 minutes
python experiments/002-who-is-on-the-ball/experiment.py --plot   # redraw the charts only
```
