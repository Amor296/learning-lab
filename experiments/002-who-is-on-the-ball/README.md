# 002 · Who is on the ball?

**Field:** ⚽ Football analytics · **Date:** 2026-12-25 · **Tools:** StatsBomb open data (360), pandas, scikit-learn

**Paper:** [Who Is on the Pitch Matters: Skill-Aware Intention Forecasting from Broadcast Tracking in Soccer](https://arxiv.org/abs/2612.37769)
(arXiv 2612.37769) · their code: [andreyshelopugin/WhoIsOnThePitch](https://github.com/andreyshelopugin/WhoIsOnThePitch)

> **Try it in your browser:** [amor296.github.io/learning-lab/002](https://amor296.github.io/learning-lab/002/): move the players,
> pick a World Cup player, and watch the forecast change with who is on the ball.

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

## Part 2: the player from his club football

**Next step from part 1:** describe the player from his club football before the tournament, as the paper does.
The paper's own club descriptors are commercial and not shared, so I built them from the club matches in StatsBomb
open data played before 20 Nov 2022: **Ligue 1 2021/22 and 2022/23, La Liga 2020/21** (74 matches). StatsBomb uses the
same player ids everywhere, so the link to the World Cup is exact. The descriptors follow the paper's list where the
data allows: pass / carry / shot shares, pass height mix and length, forward passes, incomplete passes, dribbles and
aerial duels won.

That covers **78 World Cup players** (PSG, Barcelona and their opponents), **11,930 decisions**. All models train on
every decision; players without club data simply have no club description. Scores are on those 78 players:

| Model | Action type | Pass height |
|---|:-:|:-:|
| scene | 0.423 | 0.585 |
| scene + tournament (part 1) | 0.413 | 0.574 |
| scene + club | 0.413 | 0.579 |
| **scene + club + tournament** | **0.410** | **0.572** |

<img src="club.png" width="760" alt="Gain over scene only, by World Cup actions already seen from the player">

**What I learned**

- **Club football describes a player as well as the tournament does.** For action type, a description from club
  matches alone is worth as much as one from his other World Cup matches (0.413 both), and the two together are best:
  3% better than the scene alone.
- **But it did not rescue the players we knew least about**, which was the hope. With 0-30 World Cup actions known,
  every description made things slightly worse. That group is small (about 1,400 decisions), and with only 78 players
  the club description almost names each player, so the model can learn player quirks that do not carry over.
  The paper had club data for every player; that is probably what it takes.
- **Role matters.** A player's club habits only partly carry over to his national team, where his role can change:
  club data helped less for pass height than the tournament itself did.

## Part 3: is a player's style stable? Describing him from later seasons

Club data from before the tournament is hard to get for everyone (FBref blocks automated access). My own project
[Midan](https://midan.prod.page/en) has a player table of club seasons in seven leagues, but from **after** the World Cup
(2023-24 to 2025-26). So the question changes: not "could we have forecast the tournament at the time?" but
**"does a player's club profile, years later, still say something about what he did at the World Cup?"**
No World Cup match is used to build it, so nothing leaks; it simply looks at the same player from the other side in time.

Players are linked by name **and** country, with at least 450 club minutes: **269 players**, of whom 239 have
decisions with a 360 frame, **34,148 decisions**, about half the tournament. The description: shots, goals, assists,
crosses, tackles won, interceptions, fouls committed and drawn per 90, starts and minutes share, Midan's finishing /
creation / defending percentiles, and position. (Midan's table is private: the code reads it from `MIDAN_PLAYERS`,
only the results are published here.)

| Model | Action type | Pass height |
|---|:-:|:-:|
| scene | 0.422 | 0.594 |
| scene + tournament (part 1) | 0.415 | 0.586 |
| **scene + Midan** | **0.414** | **0.586** |
| scene + Midan + tournament | 0.414 | 0.585 |

<img src="midan.png" width="760" alt="Gain over scene only by World Cup actions already seen, for tournament, Midan and both">

**What I learned**

- **Style is stable.** A profile from club seasons two to three years *after* the World Cup describes the player as
  well as his other World Cup matches do, even slightly better (0.414 against 0.415). Who a player is shows through
  the years.
- **It overlaps with the tournament.** Adding the tournament on top of Midan barely helps (0.414 to 0.414): both
  tell the model the same thing about the player.
- **It helps passes and carries, not shots.** Per action, the forecast of passes and carries improves by about 2%;
  shots do not move, even with shots per 90 in the description: the scene (distance and angle to goal) already says
  nearly everything about a shot.
- **For players we know least about, only a little.** With 0-30 World Cup actions seen, Midan helps pass height by
  0.5% and action type not at all. The bigger the sample of the player, the bigger the gain: 2.6% for action type
  with 100+ actions.
- **For Midan:** its player table carries real information about how a player plays, not only how good he is.

## Next

Get club data for every World Cup player (FBref season stats, for example) and run part 2 again: does the gain for
the players we know least about appear once the club description covers everyone?

## Run it

```bash
pip install -r requirements.txt
python experiments/002-who-is-on-the-ball/experiment.py          # downloads the data once, about 10 minutes
python experiments/002-who-is-on-the-ball/experiment.py --plot   # redraw the charts only
python experiments/002-who-is-on-the-ball/club.py                # part 2: club football, about 20 minutes
MIDAN_PLAYERS=path/to/midan_players.csv python experiments/002-who-is-on-the-ball/midan.py   # part 3 (private table)
python experiments/002-who-is-on-the-ball/export_demo.py         # rebuild the browser demo in docs/002
```
