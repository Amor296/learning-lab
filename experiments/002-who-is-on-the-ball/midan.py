"""Experiment 002, part 3: is a player's style stable? Describe him from LATER club seasons.

The player description comes from the Midan player table (club seasons 2023-24 to 2025-26,
seven leagues), i.e. from AFTER the World Cup. So this does not forecast the tournament as it
could have been done at the time; it asks whether a player's club profile years later still
says something about what he did at the World Cup. No World Cup match is used to build it.

The Midan table is private and not in this repository: pass its path as MIDAN_PLAYERS.
"""
import json
import os
import pathlib
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from data import get, matches
from experiment import FOLDS, SCENE, SEED, decisions, player_features

HERE = pathlib.Path(__file__).parent
CODES = {"Qatar": "QAT", "Ecuador": "ECU", "Senegal": "SEN", "Netherlands": "NED", "England": "ENG", "Iran": "IRN",
         "United States": "USA", "Wales": "WAL", "Argentina": "ARG", "Saudi Arabia": "KSA", "Mexico": "MEX",
         "Poland": "POL", "France": "FRA", "Australia": "AUS", "Denmark": "DEN", "Tunisia": "TUN", "Spain": "ESP",
         "Costa Rica": "CRC", "Germany": "GER", "Japan": "JPN", "Belgium": "BEL", "Canada": "CAN", "Morocco": "MAR",
         "Croatia": "CRO", "Brazil": "BRA", "Serbia": "SRB", "Switzerland": "SUI", "Cameroon": "CMR",
         "Portugal": "POR", "Ghana": "GHA", "Uruguay": "URU", "South Korea": "KOR"}
PER90 = ["Sh/90", "SoT/90", "npG_90", "Ast_90", "Crs_90", "TklW_90", "Int_90", "Fls_90", "Fld_90"]
OTHER = ["Start_Rate", "Min%", "Finishing_Pct", "Creation_Pct", "Defending_Pct"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", s).strip()


def midan_profile() -> pd.DataFrame:
    """One row per World Cup player found in Midan (same name and same country)."""
    d = pd.read_csv(os.environ["MIDAN_PLAYERS"])
    d = d[d["Min"].astype(str).str.replace(",", "").astype(float) >= 450]     # at least five full games
    d["key"] = d["Player"].map(norm) + "|" + d["Nation"].astype(str).str.upper().str[-3:]
    for c in PER90 + OTHER:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["w"] = d["Min"].astype(str).str.replace(",", "").astype(float)
    # several seasons: average weighted by minutes
    rows = []
    for key, g in d.groupby("key"):
        r = {c: np.average(g[c].fillna(g[c].mean() if g[c].notna().any() else 0), weights=g["w"]) for c in PER90 + OTHER}
        pos = ",".join(g["Pos"].astype(str))
        r |= {f"pos_{p}": float(p in pos) for p in ("GK", "DF", "MF", "FW")}
        r["seasons"] = len(g)
        rows.append({"key": key, **r})
    table = pd.DataFrame(rows).set_index("key")

    ids = {}
    for m in matches():
        for team in get(f"lineups/{m['match_id']}.json"):
            code = CODES[team["team_name"]]
            for p in team["lineup"]:
                for name in {p.get("player_nickname") or p["player_name"], p["player_name"]}:
                    key = norm(name) + "|" + code
                    if key in table.index:
                        ids[p["player_id"]] = key
    out = table.loc[list(ids.values())].copy()
    out.index = list(ids.keys())
    return out


def evaluate(df: pd.DataFrame, target: str, prof: pd.DataFrame):
    classes = sorted(df[target].unique())
    y = df[target].to_numpy()
    covered = df["player"].isin(prof.index).to_numpy()
    mid_x = prof.drop(columns="seasons").reindex(df["player"]).reset_index(drop=True).add_prefix("midan_")
    names = ("scene", "scene + tournament", "scene + Midan", "scene + Midan + tournament")
    probs = {m: np.zeros((len(df), len(classes))) for m in names}
    known = np.zeros(len(df))
    for train_idx, test_idx in GroupKFold(FOLDS).split(df, groups=df["match"]):
        tr, te = df.iloc[train_idx], df.iloc[test_idx]
        s_tr, s_te = tr[SCENE].astype(float).reset_index(drop=True), te[SCENE].astype(float).reset_index(drop=True)
        t_tr = player_features(tr, tr, leave_match_out=True)
        t_te = player_features(tr, te, leave_match_out=False)
        m_tr, m_te = mid_x.iloc[train_idx].reset_index(drop=True), mid_x.iloc[test_idx].reset_index(drop=True)
        X = {"scene": (s_tr, s_te),
             "scene + tournament": (pd.concat([s_tr, t_tr], axis=1), pd.concat([s_te, t_te], axis=1)),
             "scene + Midan": (pd.concat([s_tr, m_tr], axis=1), pd.concat([s_te, m_te], axis=1)),
             "scene + Midan + tournament": (pd.concat([s_tr, t_tr, m_tr], axis=1), pd.concat([s_te, t_te, m_te], axis=1))}
        for name, (X_tr, X_te) in X.items():
            model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                                   random_state=SEED)
            model.fit(X_tr, tr[target])
            probs[name][test_idx] = model.predict_proba(X_te)
        known[test_idx] = t_te["known_actions"].to_numpy()

    m = covered
    scores = {name: log_loss(y[m], p[m], labels=classes) for name, p in probs.items()}
    per_class = {}
    for name in ("scene", "scene + Midan"):
        per_class[name] = {c: log_loss((y[m] == c).astype(int), probs[name][m][:, i], labels=[0, 1])
                           for i, c in enumerate(classes)}
    bins = pd.cut(known[m], [-1, 30, 100, np.inf], labels=["0-30", "31-100", "100+"])
    by = []
    for b in bins.categories:
        k = np.asarray(bins == b)
        if k.sum() >= 30:
            by.append({"tournament actions known": str(b), "n": int(k.sum()),
                       **{name: log_loss(y[m][k], probs[name][m][k], labels=classes) for name in names}})
    return {"rows_scored": int(m.sum()), "players": int(df.loc[m, "player"].nunique()),
            "log_loss": scores, "per_class": per_class}, by


def chart(results):
    colors = {"scene + tournament": "#f0b43c", "scene + Midan": "#2fbf71", "scene + Midan + tournament": "#8b5cf6"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor("#0d1117")
    for ax, (task, res) in zip(axes, results.items()):
        ax.set_facecolor("#0d1117")
        base = res["by"]
        x = np.arange(len(base))
        for i, name in enumerate(colors):
            gain = [(r["scene"] - r[name]) / r["scene"] * 100 for r in base]
            bars = ax.bar(x + (i - 1) * 0.27, gain, 0.27, color=colors[name], label=name)
            ax.bar_label(bars, fmt="%+.1f", color="#e8edf2", fontsize=8)
        ax.axhline(0, color="#30363d")
        ax.set_xticks(x, [r["tournament actions known"] for r in base])
        ax.set_xlabel("World Cup actions already seen from the player", color="#9aa7b4")
        ax.set_ylabel("% better than scene only", color="#9aa7b4")
        ax.set_title(task, color="#e8edf2")
        ax.tick_params(colors="#9aa7b4")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.5, hi + 0.8)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e8edf2", fontsize=8, loc="upper left")
    fig.savefig(HERE / "midan.png", dpi=160, bbox_inches="tight")


def main():
    prof = midan_profile()
    print(len(prof), "World Cup players found in Midan (same name and country, 450+ minutes)")
    df = decisions()
    results = {"players_matched": len(prof)}
    out = {}
    for task, data, target in (("action type", df, "action"), ("pass height", df[df["action"] == "pass"], "height")):
        data = data.reset_index(drop=True)
        res, by = evaluate(data, target, prof)
        out[task] = {**res, "by": by}
        print(f"\n== {task}: {res['rows_scored']} decisions of {res['players']} players found in Midan")
        for name, v in res["log_loss"].items():
            print(f"  {name:28s} log loss {v:.4f}")
        print("  per class (scene -> scene + Midan):",
              {c: f"{res['per_class']['scene'][c]:.4f} -> {res['per_class']['scene + Midan'][c]:.4f}"
               for c in res["per_class"]["scene"]})
        print(pd.DataFrame(by).to_string(index=False))
    results |= out
    (HERE / "midan_results.json").write_text(json.dumps(results, indent=2))
    chart(out)


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:
        saved = json.loads((HERE / "midan_results.json").read_text())
        chart({k: v for k, v in saved.items() if k != "players_matched"})
    else:
        main()
