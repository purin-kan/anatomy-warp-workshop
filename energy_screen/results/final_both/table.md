# 30 images, one warp each

| warp | motion (px) | tumour overlap | height/width change (%) | edge sharpness | line tilt (deg) | motion: benign / malignant / normal | smallest to largest motion | folded cells | solver struggled |
|---|---|---|---|---|---|---|---|---|---|
| random (now) | 4.89 | 0.92 | 4.05 | 0.96 | 2.12 | 6.57 / 3.71 / 6.75 | 1.96 to 14.32 | 0 | 0/30 |
| tumour low, probe low | 2.15 | 0.99 | 2.35 | 0.97 | 1.12 | 2.94 / 1.80 / 2.63 | 0.81 to 3.39 | 0 | 0/30 |
| tumour low, probe medium | 4.10 | 0.98 | 4.40 | 0.97 | 1.46 | 5.56 / 3.40 / 5.05 | 1.54 to 6.45 | 0 | 0/30 |
| tumour low, probe high | 6.10 | 0.97 | 6.02 | 0.97 | 2.05 | 8.28 / 5.03 / 7.49 | 2.28 to 9.66 | 0 | 0/30 |
| tumour medium, probe low | 2.69 | 0.98 | 3.17 | 0.96 | 1.72 | 3.52 / 2.17 / 3.11 | 0.96 to 4.27 | 0 | 0/30 |
| tumour medium, probe medium | 4.37 | 0.97 | 5.00 | 0.98 | 2.21 | 5.97 / 3.64 / 5.33 | 1.63 to 6.90 | 0 | 0/30 |
| tumour medium, probe high | 6.25 | 0.96 | 6.28 | 0.97 | 2.40 | 8.54 / 5.20 / 7.69 | 2.33 to 9.84 | 0 | 0/30 |
| tumour high, probe low | 3.41 | 0.97 | 3.55 | 0.96 | 2.31 | 4.18 / 2.67 / 3.67 | 1.11 to 5.36 | 0 | 0/30 |
| tumour high, probe medium | 4.91 | 0.97 | 5.86 | 0.97 | 2.83 | 6.56 / 4.01 / 5.80 | 1.78 to 7.64 | 0 | 0/30 |
| tumour high, probe high | 6.59 | 0.96 | 6.75 | 0.96 | 3.06 | 9.02 / 5.48 / 8.03 | 2.44 to 10.38 | 0 | 0/30 |

Middle value (median) over the images, except the last three columns.

- **motion:** how far the tissue moves on average. Compare warps at the same motion.
- **tumour overlap:** 1 = the tumour keeps its place and outline. Tumour images only.
- **height/width change:** taller than wide is a sign of cancer, so keep this small.
- **edge sharpness:** warped / original at the tumour edge. About 1 is good.
- **line tilt:** how far the vertical scan lines lean. Real shadows run straight down.
- **benign / malignant / normal:** should be close. If one class moves much more, the warp
  itself gives away the class.
- **folded cells:** must be 0. A fold tears the tissue.
- **solver struggled:** warps where the solver had to weaken itself. Should be 0: go weaker or smoother.
