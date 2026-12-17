import glob, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
paths = glob.glob(os.path.join(HERE, "data", "masks", "*.png"))
print("looking in:", os.path.join(HERE, "data", "masks"))
print("mask files found:", len(paths))

shares = []
for p in paths:
    m = np.array(Image.open(p).convert("L")) > 127
    if m.any():
        shares.append(m.mean())          # share of the picture the tumour covers

if not shares:
    raise SystemExit("No tumour masks found. Check that data\\masks has .png files.")
print(len(shares), "masks; 10/25/50/75/90th percentile:",
      np.percentile(shares, [10, 25, 50, 75, 90]).round(3))
