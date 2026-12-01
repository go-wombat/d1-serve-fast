"""Keep the borderline candidates (bench/gen_borderline.py) that a scored run puts between 0.1 and 0.9:
python bench/select_borderline.py CANDIDATES.json SCORED.json OUT.json. data/borderline.json was selected with an
earlier build of this server (NVFP4 MLP): 1,050 of 1,200."""
import json
import sys

candidates = {i["id"]: i for i in json.load(open(sys.argv[1]))}
scored = json.load(open(sys.argv[2]))
keep = [candidates[k] for k, v in scored.items() if 0.1 <= v["p"] <= 0.9]
json.dump(keep, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
print(len(keep), "borderline texts")
