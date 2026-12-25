# 003 · Search by meaning, in Arabic and English

**Question:** a coach describes a problem in their own words ("my defenders are slow to turn", "اللعيبة بتاعتي بتفقد الكورة تحت الضغط"). Can a search engine find the right drill? And is a free model that runs on a laptop as good as a paid API?

## Setup

- **Drills:** the 15 public drills from [Midan](https://midan.prod.page/en), each written in English and Arabic.
- **Questions:** 30 coach problems, one in English and one in Egyptian Arabic for each drill. None of them repeats the drill's words; they describe the problem, not the drill.
- **Three methods:**

| Method | What it is | Cost |
|---|---|---|
| words | BM25 keyword search, with Arabic letters normalized and "ال" dropped | free |
| e5-small | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), runs on the CPU | free, 470 MB |
| Gemini | `gemini-embedding-2`, the model Midan uses today | paid API |

- Each method searches the drills in English only, Arabic only, and both.
- **Score:** hit@1 means the right drill came first. hit@3 means it was in the top 3. MRR averages 1/rank.

## Results

![results](results.png)

Right drill first (hit@1), drills in English:

| | English questions | Arabic questions | all | top 3 (all) |
|---|---|---|---|---|
| words | 47% | 0% | 23% | 30% |
| e5-small | 40% | 40% | 40% | 77% |
| **Gemini** | **87%** | **93%** | **90%** | **100%** |

Full numbers are in [results.json](results.json).

## What I learned

1. **Keyword search can't cross languages.** An Arabic question finds 0% of the English drills. Even in the same language it misses whenever the coach uses different words from the drill.
2. **Meaning works across languages.** Both embedding models score about the same on Arabic and English questions, whatever language the drills are written in.
3. **The free small model is not enough.** e5-small gets the right drill into the top 3 about three times in four, but first only 40% of the time. Gemini puts it first 90% of the time.
4. **For Midan:** keep Gemini. e5-small is only worth it as a fallback when Gemini is down, showing the top 3 instead of one answer.

## Next

- Try a bigger free model (multilingual-e5-large, or EmbeddingGemma) to see if the gap closes.
- Mix words and meaning (hybrid search), and test it on more drills.

## Run it

```bash
pip install sentence-transformers
GEMINI_API_KEY=... python experiment.py   # Gemini is skipped without the key
python experiment.py --plot              # redraw the chart from results.json
```
