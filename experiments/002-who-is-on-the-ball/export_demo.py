"""Export experiment 002 for the in-browser demo (docs/002/).

Trains the final "scene + player" models on every World Cup decision and writes:
  model.json    the gradient-boosted trees of both models, evaluated in JavaScript
  players.json  each player's habits at the tournament (from StatsBomb open data)
  moments.json  real World Cup moments with every visible player, to replay
"""
import json
import math
import pathlib
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from data import get, load_all, matches
from experiment import MIN_CARRY, SCENE, SEED, SET_PIECES, decisions, player_features, profile, counts

HERE = pathlib.Path(__file__).parent
OUT = HERE.parents[1] / "docs" / "002"


def trees(model: HistGradientBoostingClassifier, names: list[str]) -> dict:
    """Trees as flat arrays: per node [feature, threshold, left, right, missing_left, leaf_value]."""
    out = []
    for iteration in model._predictors:
        per_class = []
        for p in iteration:
            n = p.nodes
            per_class.append([[int(r["feature_idx"]), float(r["num_threshold"]), int(r["left"]), int(r["right"]),
                               int(r["missing_go_to_left"]), round(float(r["value"]), 6) if r["is_leaf"] else None]
                              for r in n])
        out.append(per_class)
    return {"features": names, "classes": [str(c) for c in model.classes_],
            "baseline": [float(b) for b in np.ravel(model._baseline_prediction)], "trees": out}


def js_predict(m: dict, x: list[float]) -> np.ndarray:
    """The same evaluation the page does, to check the export."""
    raw = np.array(m["baseline"], dtype=float)
    for iteration in m["trees"]:
        for k, nodes in enumerate(iteration):
            i = 0
            while nodes[i][5] is None:
                f, thr, left, right, miss_left, _ = nodes[i]
                v = x[f]
                go_left = miss_left if v is None or (isinstance(v, float) and math.isnan(v)) else v <= thr
                i = left if go_left else right
            raw[k] += nodes[i][5]
    if len(raw) == 1:                       # binary: one score
        p = 1 / (1 + math.exp(-raw[0]))
        return np.array([1 - p, p])
    e = np.exp(raw - raw.max())
    return e / e.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = decisions()
    models = {}
    for task, data, target in (("action", df, "action"), ("height", df[df["action"] == "pass"], "height")):
        data = data.reset_index(drop=True)
        p_tr = player_features(data, data, leave_match_out=True)
        X = pd.concat([data[SCENE].astype(float), p_tr], axis=1)
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                               early_stopping=True, random_state=SEED).fit(X, data[target])
        m = trees(model, list(X.columns))
        sample = X.sample(200, random_state=SEED)
        diff = max(abs(js_predict(m, [None if pd.isna(v) else float(v) for v in row]) - pr).max()
                   for row, pr in zip(sample.to_numpy(), model.predict_proba(sample)))
        print(f"{task}: {len(m['trees'])} rounds, export matches sklearn to {diff:.1e}")
        models[task] = m
    (OUT / "model.json").write_text(json.dumps(models, separators=(",", ":")))

    # each player's habits over the whole tournament, and the "average player"
    full = player_features(df, df.drop_duplicates("player"), leave_match_out=False)
    full.index = df.drop_duplicates("player")["player"].to_numpy()
    avg = player_features(df, pd.DataFrame({"match": [-1], "player": [-1]}), leave_match_out=False).iloc[0]
    info = df.groupby("player").agg(name=("name", "first"), n=("action", "size"))
    teams = {}
    for m in matches():
        for team in get(f"lineups/{m['match_id']}.json"):
            for p in team["lineup"]:
                teams[p["player_id"]] = (team["team_name"], p.get("player_nickname") or p["player_name"])
    players = [{"id": int(pid), "name": teams.get(pid, ("", info.loc[pid, "name"]))[1],
                "team": teams.get(pid, ("",))[0], "n": int(info.loc[pid, "n"]),
                "f": [round(float(v), 4) for v in full.loc[pid]]}
               for pid in info.index if info.loc[pid, "n"] >= 20]
    players.sort(key=lambda p: -p["n"])
    (OUT / "players.json").write_text(json.dumps(
        {"features": list(full.columns), "average": [round(float(v), 4) for v in avg], "players": players},
        separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(len(players), "players")

    # real moments to replay
    ids = {p["id"] for p in players}
    label = {m["match_id"]: f'{m["home_team"]["home_team_name"]} {m["home_score"]}-{m["away_score"]} {m["away_team"]["away_team_name"]}'
             for m in matches()}
    pool = []
    for match_id, (events, frames) in load_all().items():
        frame_of = {f["event_uuid"]: f["freeze_frame"] for f in frames}
        for e in events:
            kind = e["type"]["name"]
            if kind not in ("Pass", "Carry", "Shot") or e["player"]["id"] not in ids:
                continue
            if kind == "Pass" and (e["pass"].get("type") or {}).get("name") in SET_PIECES:
                continue
            if kind == "Shot" and e["shot"]["type"]["name"] != "Open Play":
                continue
            if kind == "Carry":
                (x0, y0), (x1, y1) = e["location"], e["carry"]["end_location"]
                if math.hypot(x1 - x0, y1 - y0) < MIN_CARRY:
                    continue
            fr = frame_of.get(e["id"])
            if not fr or len(fr) < 10:
                continue
            pool.append({"match": label[match_id], "minute": e["minute"], "player": e["player"]["id"],
                         "at": [round(v, 1) for v in e["location"]],
                         "mates": [[round(v, 1) for v in p["location"]] for p in fr if p["teammate"] and not p["actor"]],
                         "opps": [[round(v, 1) for v in p["location"]] for p in fr if not p["teammate"]],
                         "pressure": bool(e.get("under_pressure")),
                         "action": kind.lower(),
                         "height": e["pass"]["height"]["name"].split()[0].lower() if kind == "Pass" else None})
    random.seed(SEED)
    shots = [p for p in pool if p["action"] == "shot"]
    rest = [p for p in pool if p["action"] != "shot"]
    moments = random.sample(shots, 60) + random.sample(rest, 340)
    random.shuffle(moments)
    (OUT / "moments.json").write_text(json.dumps(moments, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(len(moments), "moments")


if __name__ == "__main__":
    main()
