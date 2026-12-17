import csv, os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tumour_term

with open(os.path.join(HERE, "data", "pool.csv"), newline="") as fh:
    pool = [r for r in csv.DictReader(fh) if r["class"] != "normal"]

rows = []
for r in pool:
    p = os.path.join(HERE, "data", "masks", r["stem"] + ".png")
    if os.path.exists(p):
        m = np.array(Image.open(p).convert("L")) > 127
        if m.any():
            rows.append((m.mean(), r["stem"], r["class"]))
rows.sort()

idx = np.linspace(0, len(rows) - 1, 8).round().astype(int)
pick = [rows[i] for i in idx]
for share, stem, cls in pick:
    print(f"{stem:14s} {cls:10s} tumour covers {share:.3f} of the picture, "
          f"strength x{tumour_term.size_scale(share):.2f}")
print("\npython try_it.py tumour --stems " + ",".join(s for _, s, _ in pick) + " --name size_view")