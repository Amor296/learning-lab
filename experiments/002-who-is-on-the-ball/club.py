"""Experiment 002, part 2: describe each player from his CLUB football before the World Cup.

The paper builds its player descriptors from club seasons (and cannot share them).
Here they come from the club matches in StatsBomb open data that were played before
the tournament (20 Nov 2022): Ligue 1 2021/22 and 2022/23, La Liga 2020/21.
StatsBomb uses the same player ids everywhere, so the match to the World Cup is exact.

Compares four models on the decisions of the players we know from club football:
  scene                       the 360 frame only
  scene + tournament          + habits from his other World Cup matches (part 1)
  scene + club                + habits from his club matches before the tournament
  scene + club + tournament   both
"""
import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from data import get
from experiment import FOLDS, MIN_CARRY, PRIOR, SCENE, SEED, SET_PIECES, decisions, player_features

HERE = pathlib.Path(__file__).parent
CLUB_SEASONS = [(7, 108, "Ligue 1 2021/22"), (7, 235, "Ligue 1 2022/23"), (11, 90, "La Liga 2020/21")]
WORLD_CUP_START = "2022-11-20"
MIN_CLUB_ACTIONS = 50      # a player counts as "known from club football" from this many decisions


def club_events():
    for comp, season, _ in CLUB_SEASONS:
        for m in get(f"matches/{comp}/{season}.json"):
            if m["match_date"] < WORLD_CUP_START:
                yield get(f"events/{m['match_id']}.json")


def club_profile() -> pd.DataFrame:
    """Per player: smoothed habits in club football, close to the paper's descriptors."""
    rows = []
    for events in club_events():
        for e in events:
            if "player" not in e:
                continue
            kind, pid = e["type"]["name"], e["player"]["id"]
            r = {"player": pid, "decision": 0, "pass": 0, "carry": 0, "shot": 0, "ground": 0, "low": 0, "high": 0,
                 "len_sum": 0.0, "fwd": 0, "incomplete": 0, "dribble": 0, "aerial_won": 0, "aerial_lost": 0}
            if kind == "Pass" and (e["pass"].get("type") or {}).get("name") not in SET_PIECES:
                h = e["pass"]["height"]["name"].split()[0].lower()
                r.update(decision=1, **{"pass": 1, h: 1}, len_sum=e["pass"]["length"],
                         fwd=int(e["pass"]["end_location"][0] > e["location"][0] + 5),
                         incomplete=int("outcome" in e["pass"]), aerial_won=int(bool(e["pass"].get("aerial_won"))))
            elif kind == "Carry":
                (x0, y0), (x1, y1) = e["location"], e["carry"]["end_location"]
                if math.hypot(x1 - x0, y1 - y0) >= MIN_CARRY:
                    r.update(decision=1, carry=1)
            elif kind == "Shot" and e["shot"]["type"]["name"] == "Open Play":
                r.update(decision=1, shot=1, aerial_won=int(bool(e["shot"].get("aerial_won"))))
            elif kind == "Dribble":
                r.update(dribble=1)
            elif kind == "Duel" and e.get("duel", {}).get("type", {}).get("name") == "Aerial Lost":
                r.update(aerial_lost=1)
            elif kind == "Clearance" and e.get("clearance", {}).get("aerial_won"):
                r.update(aerial_won=1)
            else:
                continue
            rows.append(r)
    c = pd.DataFrame(rows).groupby("player").sum()
    tot = c.sum()
    out = pd.DataFrame({"club_actions": c["decision"]})
    n, npass = c["decision"], c["pass"]
    for k in ("pass", "carry", "shot"):
        out[f"club_p_{k}"] = (c[k] + PRIOR * tot[k] / tot["decision"]) / (n + PRIOR)
    for k in ("ground", "low", "high", "fwd", "incomplete"):
        out[f"club_p_{k}"] = (c[k] + PRIOR * tot[k] / tot["pass"]) / (npass + PRIOR)
    out["club_avg_len"] = (c["len_sum"] + PRIOR * tot["len_sum"] / tot["pass"]) / (npass + PRIOR)
    out["club_dribbles"] = (c["dribble"] + PRIOR * tot["dribble"] / tot["decision"]) / (n + PRIOR)
    duels = c["aerial_won"] + c["aerial_lost"]
    out["club_aerial_win"] = (c["aerial_won"] + 5 * tot["aerial_won"] / (tot["aerial_won"] + tot["aerial_lost"])) / (duels + 5)
    return out


def evaluate(df: pd.DataFrame, target: str, club: pd.DataFrame):
    classes = sorted(df[target].unique())
    y = df[target].to_numpy()
    covered = df["player"].map(club["club_actions"]).fillna(0).to_numpy() >= MIN_CLUB_ACTIONS
    club_x = club.drop(columns="club_actions").reindex(df["player"]).reset_index(drop=True)
    club_x[~covered] = np.nan        # players we do not know from club football: missing, the model learns that
    names = ("scene", "scene + tournament", "scene + club", "scene + club + tournament")
    probs = {m: np.zeros((len(df), len(classes))) for m in names}
    known = np.zeros(len(df))
    for train_idx, test_idx in GroupKFold(FOLDS).split(df, groups=df["match"]):
        tr, te = df.iloc[train_idx], df.iloc[test_idx]
        s_tr, s_te = tr[SCENE].astype(float).reset_index(drop=True), te[SCENE].astype(float).reset_index(drop=True)
        t_tr = player_features(tr, tr, leave_match_out=True)
        t_te = player_features(tr, te, leave_match_out=False)
        c_tr, c_te = club_x.iloc[train_idx].reset_index(drop=True), club_x.iloc[test_idx].reset_index(drop=True)
        X = {"scene": (s_tr, s_te),
             "scene + tournament": (pd.concat([s_tr, t_tr], axis=1), pd.concat([s_te, t_te], axis=1)),
             "scene + club": (pd.concat([s_tr, c_tr], axis=1), pd.concat([s_te, c_te], axis=1)),
             "scene + club + tournament": (pd.concat([s_tr, t_tr, c_tr], axis=1), pd.concat([s_te, t_te, c_te], axis=1))}
        for name, (X_tr, X_te) in X.items():
            model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                                   random_state=SEED)
            model.fit(X_tr, tr[target])
            probs[name][test_idx] = model.predict_proba(X_te)
        known[test_idx] = t_te["known_actions"].to_numpy()

    # scores on the players we know from club football, where the club description exists
    m = covered
    scores = {name: log_loss(y[m], p[m], labels=classes) for name, p in probs.items()}
    bins = pd.cut(known[m], [-1, 30, 100, np.inf], labels=["0-30", "31-100", "100+"])
    by = []
    for b in bins.categories:
        k = np.asarray(bins == b)
        if k.sum() >= 30:
            by.append({"tournament actions known": str(b), "n": int(k.sum()),
                       **{name: log_loss(y[m][k], probs[name][m][k], labels=classes) for name in names}})
    return {"rows_scored": int(m.sum()), "players": int(df.loc[m, "player"].nunique()), "log_loss": scores}, by


def chart(results):
    colors = {"scene": "#3b82f6", "scene + tournament": "#f0b43c", "scene + club": "#2fbf71",
              "scene + club + tournament": "#8b5cf6"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor("#0d1117")
    for ax, (task, res) in zip(axes, results.items()):
        ax.set_facecolor("#0d1117")
        base = res["by"]
        labels = [r["tournament actions known"] for r in base]
        x = np.arange(len(labels))
        for i, name in enumerate(list(colors)[1:]):
            gain = [(r["scene"] - r[name]) / r["scene"] * 100 for r in base]
            bars = ax.bar(x + (i - 1) * 0.27, gain, 0.27, color=colors[name], label=name)
            ax.bar_label(bars, fmt="%+.1f", color="#e8edf2", fontsize=8)
        ax.axhline(0, color="#30363d")
        ax.set_xticks(x, labels)
        ax.set_xlabel("World Cup actions already seen from the player", color="#9aa7b4")
        ax.set_ylabel("% better than scene only", color="#9aa7b4")
        ax.set_title(task, color="#e8edf2")
        ax.tick_params(colors="#9aa7b4")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.5, hi + 0.8)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e8edf2", fontsize=8, loc="upper left")
    fig.savefig(HERE / "club.png", dpi=160, bbox_inches="tight")


def main():
    club = club_profile()
    print(len(club), "players in club data,", int((club["club_actions"] >= MIN_CLUB_ACTIONS).sum()), "with",
          MIN_CLUB_ACTIONS, "+ decisions")
    df = decisions()
    results = {}
    for task, data, target in (("action type", df, "action"), ("pass height", df[df["action"] == "pass"], "height")):
        data = data.reset_index(drop=True)
        res, by = evaluate(data, target, club)
        results[task] = {**res, "by": by}
        print(f"\n== {task}: {res['rows_scored']} decisions of {res['players']} players known from club football")
        for name, v in res["log_loss"].items():
            print(f"  {name:27s} log loss {v:.4f}")
        print(pd.DataFrame(by).to_string(index=False))
    (HERE / "club_results.json").write_text(json.dumps(results, indent=2))
    chart(results)


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:
        chart(json.loads((HERE / "club_results.json").read_text()))
    else:
        main()
