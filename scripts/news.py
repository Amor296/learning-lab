"""Weekly news digest for learning-lab.

Reads public RSS/Atom feeds (no API keys), keeps what was published in the last
DAYS days, writes news/YYYY-MM-DD.md, adds every new item to the archive of all
news so far (news/all-news.csv, shown as a table on GitHub, and news/all-news.xlsx
for Excel), and refreshes the news index and the "This week" block in the README.
"""
from __future__ import annotations

import csv
import datetime as dt
import email.utils
import gzip
import pathlib
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

DAYS = 8          # a week plus a day of overlap, so nothing falls between two runs
PER_FEED = 4      # at most this many items from one feed
ROOT = pathlib.Path(__file__).resolve().parent.parent
ARXIV = "http://export.arxiv.org/api/query?sortBy=submittedDate&sortOrder=descending&max_results=15&search_query="

SECTIONS = [
    ("⚽ Football analytics", [
        ("arXiv", ARXIV + "(abs:football+OR+abs:soccer)+AND+(cat:cs.LG+OR+cat:stat.AP+OR+cat:cs.AI+OR+cat:cs.CV)"),
        ("statsbombpy releases", "https://github.com/statsbomb/statsbombpy/releases.atom"),
        ("mplsoccer releases", "https://github.com/andrewRowlinson/mplsoccer/releases.atom"),
    ]),
    ("🤖 AI", [
        ("Google DeepMind", "https://deepmind.google/blog/rss.xml"),
        ("Google AI", "https://blog.google/technology/ai/rss/"),
        ("OpenAI", "https://openai.com/news/rss.xml"),
        ("Hugging Face", "https://huggingface.co/blog/feed.xml"),
    ]),
    ("⚛️ Quantum computing", [
        ("Qiskit releases", "https://github.com/Qiskit/qiskit/releases.atom"),
        ("arXiv quant-ph", ARXIV + "cat:quant-ph+AND+(abs:algorithm+OR+abs:qiskit)"),
    ]),
    ("📊 Data tools", [
        ("pandas releases", "https://github.com/pandas-dev/pandas/releases.atom"),
    ]),
]

ATOM = "{http://www.w3.org/2005/Atom}"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "learning-lab-news/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def parse_date(text: str | None) -> dt.datetime | None:
    if not text:
        return None
    text = text.strip()
    try:
        d = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            d = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def items(xml: bytes) -> list[tuple[str, str, dt.datetime | None]]:
    root = ET.fromstring(xml)
    out = []
    for e in root.iter(ATOM + "entry"):
        link = ""
        for l in e.findall(ATOM + "link"):
            if l.get("rel", "alternate") == "alternate":
                link = l.get("href", "")
                break
        date = (e.findtext(ATOM + "published") or e.findtext(ATOM + "updated"))
        out.append((clean(e.findtext(ATOM + "title")), link, parse_date(date)))
    for e in root.iter("item"):
        out.append((clean(e.findtext("title")), clean(e.findtext("link")), parse_date(e.findtext("pubDate"))))
    return out


def collect(since: dt.datetime) -> dict[str, list[tuple[str, str, str, str]]]:
    result: dict[str, list[tuple[str, str, str, str]]] = {}
    for section, feeds in SECTIONS:
        rows: list[tuple[str, str, str, str]] = []
        for source, url in feeds:
            try:
                entries = items(fetch(url))
            except Exception as exc:  # one broken feed must not stop the digest
                print(f"skip {source}: {exc}", file=sys.stderr)
                continue
            fresh = [(t, l, d) for t, l, d in entries if t and l and d and d >= since]
            rows += [(t, l, source, d.date().isoformat()) for t, l, d in fresh[:PER_FEED]]
        result[section] = rows
    return result


FIELDS = ["published", "found", "section", "source", "title", "link"]


def archive(news: dict[str, list[tuple[str, str, str, str]]], today: str) -> int:
    """Add this week's items to the archive of all news; returns how many it holds."""
    path = ROOT / "news" / "all-news.csv"
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    seen = {r["link"] for r in rows}
    for section, items_ in news.items():
        name = section.split(" ", 1)[-1]
        for t, l, s, d in items_:
            if l not in seen:
                seen.add(l)
                rows.append({"published": d, "found": today, "section": name, "source": s, "title": t, "link": l})
    rows.sort(key=lambda r: (r["published"], r["title"]), reverse=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    write_xlsx(rows)
    return len(rows)


def write_xlsx(rows: list[dict[str, str]]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "All news"
    heads = ["Published", "Found", "Section", "Source", "Title", "Link"]
    ws.append(heads)
    for r in rows:
        ws.append([r[k] for k in FIELDS])
    fill = PatternFill("solid", fgColor="0D1117")
    for c in ws[1]:
        c.font = Font(bold=True, color="2FBF71")
        c.fill = fill
    for i in range(2, ws.max_row + 1):
        cell = ws.cell(i, 6)
        cell.hyperlink = cell.value
        cell.font = Font(color="1F6FEB", underline="single")
        ws.cell(i, 5).alignment = Alignment(wrap_text=True, vertical="top")
    for i, width in enumerate([12, 12, 20, 22, 80, 60], 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(ROOT / "news" / "all-news.xlsx")


def main() -> None:
    now = dt.datetime.now(dt.timezone.utc)
    today = now.date().isoformat()
    news = collect(now - dt.timedelta(days=DAYS))

    lines = [f"# Weekly digest: {today}", "",
             f"What was published in the {DAYS} days before {today}. Pick one thing, try it, and add an experiment.", ""]
    for section, rows in news.items():
        lines += [f"## {section}", ""]
        lines += [f"- [{t}]({l}) · *{s}*" for t, l, s, _ in rows] or ["- Nothing new this week."]
        lines.append("")
    path = ROOT / "news" / f"{today}.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    digests = sorted((ROOT / "news").glob("20*.md"), reverse=True)
    index = ["# News", "",
             "Every item ever collected is in **[all-news.csv](all-news.csv)** (opens as a searchable table here on GitHub)",
             "and **[all-news.xlsx](all-news.xlsx)** (download for Excel).", "",
             "A digest every week, newest first:", ""]
    index += [f"- [{p.stem}]({p.name})" for p in digests]
    (ROOT / "news" / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")

    total = archive(news, today)
    block = [f"**[Digest of {today}](news/{today}.md)** · [all digests](news/README.md) · "
             f"[all {total} news so far](news/all-news.csv) ([Excel](news/all-news.xlsx))", ""]
    for section, rows in news.items():
        if rows:
            t, l, s, _ = rows[0]
            block.append(f"- **{section}:** [{t}]({l})")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = re.sub(r"(<!-- NEWS:START -->).*?(<!-- NEWS:END -->)",
                  lambda m: m.group(1) + "\n" + "\n".join(block) + "\n" + m.group(2), text, flags=re.S)
    readme.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"wrote {path.name}: " + ", ".join(f"{k} {len(v)}" for k, v in news.items()))


if __name__ == "__main__":
    main()
