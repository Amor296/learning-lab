"""Experiment 002: does knowing WHO has the ball help forecast WHAT he does with it?

A small replication of "Who Is on the Pitch Matters" (arXiv 2612.37769) with
StatsBomb open data for the 2022 World Cup (events + 360 freeze frames).

Two tasks, each with two models compared on matches they never saw:
  1. action type in open play: pass / carry (5 m or more) / shot
  2. for passes: height, ground / low / high
Model "scene" sees only the 360 frame around the player.
Model "scene + player" also sees a short description of the player, built only
from the training matches of each fold (never from the match being tested).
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
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold

from data import load_all

HERE = pathlib.Path(__file__).parent
SET_PIECES = {"Throw-in", "Free Kick", "Corner", "Goal Kick", "Kick Off"}
MIN_CARRY = 5.0          # metres (StatsBomb units are yards; close enough for a threshold)
PRIOR = 20               # shrink a player's rates toward the average, as if we had seen 20 average actions
FOLDS = 8
SEED = 7


# ---------- 1. one row per decision on the ball ----------
def decisions() -> pd.DataFrame:
    rows = []
    for match_id, (events, frames) in load_all().items():
        frame_of = {f["event_uuid"]: f["freeze_frame"] for f in frames}
        for e in events:
            kind = e["type"]["name"]
            if kind == "Pass":
                if (e["pass"].get("type") or {}).get("name") in SET_PIECES:
                    continue
                label = "pass"
                height = e["pass"]["height"]["name"].split()[0].lower()   # ground / low / high
                length = e["pass"]["length"]
                forward = e["pass"]["end_location"][0] > e["location"][0] + 5
            elif kind == "Carry":
                (x0, y0), (x1, y1) = e["location"], e["carry"]["end_location"]
                if math.hypot(x1 - x0, y1 - y0) < MIN_CARRY:
                    continue
                label, height, length, forward = "carry", None, None, None
            elif kind == "Shot":
                if e["shot"]["type"]["name"] != "Open Play":
                    continue
                label, height, length, forward = "shot", None, None, None
            else:
                continue
            frame = frame_of.get(e["id"])
            if not frame:
                continue
            rows.append({"match": match_id, "player": e["player"]["id"], "name": e["player"]["name"],
                         "action": label, "height": height, "pass_length": length, "forward": forward,
                         "under_pressure": bool(e.get("under_pressure")), **scene(e["location"], frame)})
    return pd.DataFrame(rows)


def scene(loc, frame) -> dict:
    """What the 360 frame shows around the player on the ball (no identities in it)."""
    x, y = loc
    opp = np.array([p["location"] for p in frame if not p["teammate"]] or [[np.nan, np.nan]])
    mates = np.array([p["location"] for p in frame if p["teammate"] and not p["actor"]] or [[np.nan, np.nan]])
    d_opp = np.hypot(opp[:, 0] - x, opp[:, 1] - y)
    gx, gy = 120 - x, 40 - y
    return {
        "x": x, "y": y,
        "goal_dist": math.hypot(gx, gy),
        "goal_angle": abs(math.atan2(gy, gx)),
        "nearest_opp": np.nanmin(d_opp) if np.isfinite(d_opp).any() else 30.0,
        "opp_5m": int(np.nansum(d_opp < 5)),
        "opp_10m": int(np.nansum(d_opp < 10)),
        "opp_ahead": int(np.nansum(opp[:, 0] > x)),
        "mates_ahead": int(np.nansum(mates[:, 0] > x)),
        "mates_visible": int(np.isfinite(mates[:, 0]).sum()),
        "opp_visible": int(np.isfinite(opp[:, 0]).sum()),
    }


# ---------- 2. who is on the ball ----------
COUNTS = ["n", "pass", "carry", "shot", "ground", "low", "high", "len_sum", "fwd_sum"]


def counts(df: pd.DataFrame) -> pd.DataFrame:
    """Raw counts per (match, player): how many actions of each kind, pass heights, lengths."""
    c = pd.DataFrame({"match": df["match"], "player": df["player"], "n": 1})
    for a in ("pass", "carry", "shot"):
        c[a] = (df["action"] == a).astype(int)
    for h in ("ground", "low", "high"):
        c[h] = (df["height"] == h).astype(int)
    c["len_sum"] = df["pass_length"].fillna(0)
    c["fwd_sum"] = df["forward"].fillna(False).astype(int)
    return c.groupby(["match", "player"])[COUNTS].sum()


def profile(c: pd.DataFrame, avg: dict) -> pd.DataFrame:
    """Smoothed habits from counts: rates pulled toward the average when we know little."""
    out = pd.DataFrame({"known_actions": c["n"]})
    for a in ("pass", "carry", "shot"):
        out[f"p_{a}"] = (c[a] + PRIOR * avg[a]) / (c["n"] + PRIOR)
    for k in ("ground", "low", "high", "len", "fwd"):
        num = c[k] if k in c else c[f"{k}_sum"]
        out[f"p_{k}"] = (num + PRIOR * avg[k]) / (c["pass"] + PRIOR)
    return out


def player_features(train: pd.DataFrame, part: pd.DataFrame, leave_match_out: bool) -> pd.DataFrame:
    """Description of the player on the ball, from training matches only.

    For training rows the player's own match is left out too, so the model learns
    how much a description from OTHER matches is worth, the same situation it meets on test.
    """
    per = counts(train)
    total = per.groupby("player").sum()
    passes = train["action"] == "pass"
    avg = {a: (train["action"] == a).mean() for a in ("pass", "carry", "shot")}
    avg |= {h: (train.loc[passes, "height"] == h).mean() for h in ("ground", "low", "high")}
    avg |= {"len": train.loc[passes, "pass_length"].mean(), "fwd": train.loc[passes, "forward"].astype(float).mean()}
    known = total.reindex(part["player"]).fillna(0).to_numpy()
    if leave_match_out:
        own = per.reindex(pd.MultiIndex.from_arrays([part["match"], part["player"]])).fillna(0).to_numpy()
        known = known - own
    c = pd.DataFrame(known, columns=COUNTS)
    return profile(c, avg)


SCENE = ["x", "y", "goal_dist", "goal_angle", "nearest_opp", "opp_5m", "opp_10m",
         "opp_ahead", "mates_ahead", "mates_visible", "opp_visible", "under_pressure"]


def evaluate(df: pd.DataFrame, target: str) -> tuple[dict, pd.DataFrame]:
    classes = sorted(df[target].unique())
    y = df[target].to_numpy()
    probs = {m: np.zeros((len(df), len(classes))) for m in ("prior", "scene", "scene + player")}
    known = np.zeros(len(df))
    for train_idx, test_idx in GroupKFold(FOLDS).split(df, groups=df["match"]):
        tr, te = df.iloc[train_idx], df.iloc[test_idx]
        p_tr = player_features(tr, tr, leave_match_out=True)
        p_te = player_features(tr, te, leave_match_out=False)
        X = {"scene": (tr[SCENE].astype(float).reset_index(drop=True), te[SCENE].astype(float).reset_index(drop=True))}
        X["scene + player"] = (pd.concat([X["scene"][0], p_tr], axis=1), pd.concat([X["scene"][1], p_te], axis=1))
        probs["prior"][test_idx] = tr[target].value_counts(normalize=True).reindex(classes).to_numpy()
        for name, (X_tr, X_te) in X.items():
            model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                                   random_state=SEED)
            model.fit(X_tr, tr[target])
            probs[name][test_idx] = model.predict_proba(X_te)
        known[test_idx] = p_te["known_actions"].to_numpy()

    scores = {m: {"log_loss": log_loss(y, p, labels=classes),
                  "accuracy": accuracy_score(y, np.array(classes)[p.argmax(1)])} for m, p in probs.items()}
    # how much the player description helps, by how much we know about the player
    bins = pd.cut(known, [-1, 0, 30, 100, np.inf], labels=["unseen", "1-30", "31-100", "100+"])
    rows = []
    for b in bins.categories:
        m = np.asarray(bins == b)
        if m.sum() < 30:
            continue
        rows.append({"known actions": b, "n": int(m.sum()),
                     **{name: log_loss(y[m], probs[name][m], labels=classes) for name in ("scene", "scene + player")}})
    return scores, pd.DataFrame(rows)


def main():
    df = decisions()
    print(len(df), "decisions from", df["match"].nunique(), "matches,", df["player"].nunique(), "players")
    print(df["action"].value_counts().to_dict())
    results, breakdown = {}, {}
    for task, data, target in (("action type", df, "action"), ("pass height", df[df["action"] == "pass"], "height")):
        data = data.reset_index(drop=True)
        scores, by_known = evaluate(data, target)
        results[task] = {"rows": len(data), "classes": data[target].value_counts().to_dict(), **scores}
        breakdown[task] = by_known
        print(f"\n== {task} ({len(data)} rows)")
        for m, s in scores.items():
            print(f"  {m:15s} log loss {s['log_loss']:.4f}  accuracy {s['accuracy']:.3f}")
        print(by_known.to_string(index=False))
    (HERE / "results.json").write_text(json.dumps(
        {"results": results, "by_known_actions": {k: v.to_dict("records") for k, v in breakdown.items()}},
        indent=2, default=str))
    chart(results, breakdown)


def chart(results, breakdown):
    colors = {"prior": "#3b4252", "scene": "#3b82f6", "scene + player": "#2fbf71"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.patch.set_facecolor("#0d1117")
    for ax, (task, res) in zip(axes, results.items()):
        ax.set_facecolor("#0d1117")
        names = list(colors)
        vals = [res[n]["log_loss"] for n in names]
        bars = ax.bar(names, vals, color=[colors[n] for n in names])
        ax.bar_label(bars, fmt="%.3f", color="#e8edf2")
        ax.set_ylim(min(vals) * 0.8, max(vals) * 1.05)
        ax.set_title(f"{task}: log loss (lower is better)", color="#e8edf2", fontsize=11)
        ax.tick_params(colors="#9aa7b4")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(HERE / "results.png", dpi=160, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    fig.patch.set_facecolor("#0d1117")
    for ax, (task, tab) in zip(axes, breakdown.items()):
        ax.set_facecolor("#0d1117")
        gain = (tab["scene"] - tab["scene + player"]) / tab["scene"] * 100
        bars = ax.bar(tab["known actions"].astype(str), gain, color="#8b5cf6")
        ax.bar_label(bars, labels=[f"{g:+.1f}%\n(n={n})" for g, n in zip(gain, tab["n"])], color="#e8edf2", fontsize=8)
        ax.axhline(0, color="#30363d")
        lo, hi = min(gain.min(), 0), max(gain.max(), 0)
        ax.set_ylim(lo - 0.6, hi + 0.8)
        ax.set_title(f"{task}: gain from knowing the player", color="#e8edf2", fontsize=11)
        ax.set_xlabel("actions we had seen from the player", color="#9aa7b4")
        ax.tick_params(colors="#9aa7b4")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(HERE / "by_player_knowledge.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:      # redraw the charts from results.json without retraining
        saved = json.loads((HERE / "results.json").read_text())
        chart(saved["results"], {k: pd.DataFrame(v) for k, v in saved["by_known_actions"].items()})
    else:
        main()
