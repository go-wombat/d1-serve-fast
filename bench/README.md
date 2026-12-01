# Bench

Everything the results in [results/](../results) were measured with. Run from the repository root against a
running server.

| Script | |
| --- | --- |
| `gen_texts.py OUT.json` | 200 texts with and without personal data, in English, Dutch, French and Danish (`data/texts.json`) |
| `gen_borderline.py OUT.json [count]` | candidates with weak or partial identifiers: a first name, an internal address, an order number |
| `select_borderline.py CANDIDATES SCORED OUT` | keep the candidates a scored run puts between 0.1 and 0.9 (`data/borderline.json`) |
| `gen_long.py data/borderline.json OUT.json` | 120 documents of 600–6,000 tokens around borderline sentences |
| `gen_pictures.py OUT_DIR [FONT_DIR]` | 88 pictures: documents, screens, charts, notes, at 512×384 to 2400×1600 |
| `score.py --url --texts/--pictures [--concurrency N] --out` | P(yes) per item from a server |
| `compare.py REFERENCE NAME=RUN...` | changes and flips against a reference run; `--speed` for picture times |
| `speed.py --url --out` | server time by text length, and bursts of 2, 4 and 8 requests |
| `stress.py URL ROUNDS PICTURE_DIR` | random mixes of pictures and texts at once; flags slow or failed rounds |
| `profile_requests.py OUT [--pictures DIR] -- server args` | where each kind of request spends its time, in-process |
| `kernels.py` | attention backends, FP8 matmuls and the power cap, without the model |

All data is synthetic; names, numbers and addresses are made up. The generators are seeded, so they write the same
sets again. The BF16 reference is this server with `--quant none`.
