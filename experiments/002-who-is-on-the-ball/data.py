"""Download StatsBomb open data for the 2022 FIFA World Cup (events + 360 frames).

Files are cached in .data/ next to this script, so later runs are offline.
"""
import json
import pathlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION, SEASON = 43, 106          # FIFA World Cup 2022
CACHE = pathlib.Path(__file__).parent / ".data"


def get(path: str):
    file = CACHE / path
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=120) as r:
            file.write_bytes(r.read())
    return json.loads(file.read_text(encoding="utf-8"))


def matches() -> list[dict]:
    return get(f"matches/{COMPETITION}/{SEASON}.json")


def load_all() -> dict[int, tuple[list, list]]:
    """{match_id: (events, frames)} for every match of the tournament."""
    ids = [m["match_id"] for m in matches()]

    def one(mid):
        return mid, (get(f"events/{mid}.json"), get(f"three-sixty/{mid}.json"))

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, ids))


if __name__ == "__main__":
    data = load_all()
    print(len(data), "matches,", sum(len(e) for e, _ in data.values()), "events,",
          sum(len(f) for _, f in data.values()), "360 frames")
