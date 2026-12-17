"""Does a warp keep the signs that doctors use to judge a tumour?

    python check_signs.py                      random warp, then each warp alone and both together
    python check_signs.py both                 all 9 combinations
    python check_signs.py tumour               one warp at low, medium, high (or: probe)
    python check_signs.py --test               do the measures detect the signs? (no warps)

Options:
    --images 24            how many tumour images, half benign and half malignant
    --stems benign10,...   your own tumour images instead
    --name my_test         folder name inside results/

The signs are in READING.md (Dhakal 2025), except sharpness, which is an extra measure.
Each one is measured before and after the warp (pictures in sign_measures.png):

    shape       outline  how far the outline is from a smooth oval (0 = a perfect oval)
    spikes      edge     outline length / length of a rubber band around it (1 = no spikes)
    sharpness   edge     brightness step at the edge of the tumour
    tallness    height / width (above 1 = taller than wide)
    shadow      brightness below the tumour minus beside it, at the same depth (below 0 = dark)
    lean        degrees that a straight shadow below the tumour leans after the warp

Similar measures in published papers (the formulas here are simplified, not copied):

    Fleury and Marcomini 2019, https://doi.org/10.1186/s41747-019-0112-7
        shape: area difference with an oval. tallness: height / width.
        sharpness: brightness outside minus inside the edge.
        shadow: brightness below the tumour, compared there with the tumour itself.
        Here it is compared with the tissue beside it.
    Pan et al. 2024, https://doi.org/10.21037/qims-23-1652
        spikes: the same formula, called convexity there.

Output in results/<name>/: signs.md (the table), signs.csv (every image), worst.png.

How to read signs.md. A change is a percentage of how much the sign normally differs between
tumours (the standard deviation over all tumour images): 10% = a tenth of the normal spread.

  Table 1, size of the change (median over the images, direction ignored). Smaller is better.
    motion            how far the picture moves, in pixels
    height/width      the sign "tallness"
    shadow lean       0 is best, because real shadows run straight down
    no warp (error)   the picture is only shifted by half a pixel: the error of the measure.
                      A warp close to this row does not change the sign.
    line below        the largest value of the other signs, and the flips: tumours that change
                      from taller-than-wide to wider-than-tall, or back

  Table 2, direction of the change (median of each class).
    height/width      minus = flatter, plus = taller
    shadow            minus = darker, plus = lighter
    bold              the two classes differ by 10 points or more, so the warp also changes
                      the difference between benign and malignant

A change in one direction may be realistic: real pressure also flattens tissue.
Compare warps at a similar motion, because a weaker warp changes every sign less.

Limits: these numbers show whether a warp keeps the signs. They do not prove that a picture
looks real, and there is no accepted limit for a change that is too big. Normal images have no
tumour, so they are not used.
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                              # noqa: E402
from contourpy import contour_generator                         # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates      # noqa: E402
from scipy.spatial import ConvexHull                            # noqa: E402

from engine import load_image, run_image, source_coords         # noqa: E402

DATA = os.path.join(HERE, "data")
LEVELS = ("low", "medium", "high")
SIGNS = ("shape", "spikes", "sharpness", "tallness", "shadow")
ABOVE_IS_CANCER = {"shape": 1, "spikes": 1, "sharpness": -1, "tallness": 1, "shadow": -1}


# ------------------------------------------------------------------ the measures

def outline(soft):
    """The longest 0.5 contour of a soft mask, as (x, y) points with sub-pixel positions."""
    padded = np.pad(soft, 2)                                    # closes tumours at the picture edge
    lines = contour_generator(z=padded).lines(0.5)
    return max(lines, key=len) - 2.0 if lines else None


def length(p):
    return float(np.hypot(*(np.roll(p, -1, 0) - p).T).sum())


def oval_distance(m):
    """1 - overlap (Dice) of the mask with the oval that has the same centre, area and spread."""
    r, c = np.nonzero(m)
    pts = np.stack([c, r]).astype(float)
    mid = pts.mean(1, keepdims=True)
    inv = np.linalg.inv(np.cov(pts) + np.eye(2) * 1e-6)
    rr, cc = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    d = np.stack([cc.ravel(), rr.ravel()]) - mid
    q = np.einsum("ij,ik,kj->j", d, inv, d).reshape(m.shape)
    oval = q <= np.sort(q.ravel())[min(m.sum(), q.size - 1)]    # same area as the mask
    return float(1 - 2 * (oval & m).sum() / (oval.sum() + m.sum()))


def signs(gray, soft):
    """All signs of one picture. gray in [0, 1], soft = mask in [0, 1] before thresholding."""
    nan = float("nan")
    out = dict.fromkeys(SIGNS, nan)
    soft = gaussian_filter(soft, 1.0)                           # removes the pixel steps of the mask
    m = soft > 0.5
    p = outline(soft)
    if m.sum() < 30 or p is None or len(p) < 8:
        return out
    out["shape"] = oval_distance(m)
    hull = p[ConvexHull(p).vertices]
    out["spikes"] = length(p) / length(hull)
    w, h = np.ptp(p, axis=0)
    out["tallness"] = float(h / w)

    # sharpness: just outside minus just inside the outline, along its normal
    smooth = gaussian_filter(gray, 1.0)
    gy, gx = np.gradient(gaussian_filter(soft, 1.0))
    xs, ys = p.T
    nx, ny = (map_coordinates(g, [ys, xs], order=1, mode="nearest") for g in (gx, gy))
    size = np.hypot(nx, ny) + 1e-9
    inside, outside = (map_coordinates(smooth, [ys + k * ny / size, xs + k * nx / size], order=1, mode="nearest")
                       for k in (3.0, -3.0))
    out["sharpness"] = float((outside - inside).mean())

    # shadow: the middle of the tumour's width, from its lower edge down, against both sides
    H, W = gray.shape
    left, right = xs.min(), xs.max()
    bottom, width = ys.max(), right - left
    top, end = int(bottom) + 4, int(min(H - 4, bottom + 4 + max(20, 0.8 * h)))
    if end - top >= 10:
        col = np.arange(W)
        below = (col > left + 0.2 * width) & (col < right - 0.2 * width)
        gap, side = 0.15 * width, max(10.0, 0.6 * width)
        beside = ((col < left - gap) & (col > left - gap - side)) | ((col > right + gap) & (col < right + gap + side))
        if below.sum() >= 5 and beside.sum() >= 8:
            band = gray[top:end]
            out["shadow"] = float((band[:, below].mean(1) - band[:, beside].mean(1)).mean())
    return out


# ------------------------------------------------------------------ before and after

def before_after(r):
    """Signs of one picture before and after its warp. r = one result of engine.run_image."""
    _, gray, mask = load_image(DATA, r["stem"])
    H, W = gray.shape
    kp, row = r["keep"][0], r["rows"][0]
    at = source_coords(SimpleNamespace(x=kp["x"], y=kp["y"], L=r["L"], n=r["n"]), H, W)
    new_gray, new_soft = (map_coordinates(a, at, order=1, mode="nearest") for a in (gray, mask.astype(float)))
    return signs(gray, mask.astype(float)), signs(new_gray, new_soft), row["posterior_tilt_deg"], row["mean_disp_px"]


def no_warp(stem):
    """The picture moved by half a pixel: what the measures report when nothing really changed."""
    _, gray, mask = load_image(DATA, stem)
    r, c = np.mgrid[0:gray.shape[0], 0:gray.shape[1]] + 0.5
    new_gray, new_soft = (map_coordinates(a, [r, c], order=1, mode="nearest") for a in (gray, mask.astype(float)))
    return signs(gray, mask.astype(float)), signs(new_gray, new_soft), 0.0, 0.0


def pool():
    with open(os.path.join(DATA, "pool.csv"), newline="") as fh:
        return [(r["stem"], r["class"]) for r in csv.DictReader(fh) if r["class"] != "normal"]


def choose(n):
    """The tumour images of the fixed test set first, then others from the pool, half of each class."""
    with open(os.path.join(DATA, "screen_set.csv"), newline="") as fh:
        first = [(r["stem"], r["class"]) for r in csv.DictReader(fh) if r["class"] != "normal"]
    rest = [x for x in pool() if x not in first]
    rest = [rest[i] for i in np.random.default_rng(0).permutation(len(rest))]
    out = []
    for c in ("benign", "malignant"):
        out += [x for x in first + rest if x[1] == c][:n // 2]
    return out


def auc(high, low):
    """Chance that a random value of `high` is above a random value of `low` (0.5 = no difference)."""
    h, l = np.asarray(high)[:, None], np.asarray(low)[None, :]
    return float((h > l).mean() + 0.5 * (h == l).mean())


def test():
    """Do the measures separate benign from malignant in the direction the paper gives?"""
    rows = [(c, no_warp(s)) for s, c in pool()]
    print(f"{len(rows)} tumour images\n\n| sign | benign | malignant | AUC | error of the measure |\n|---|---|---|---|---|")
    for k in SIGNS:
        v = {c: [r[0][k] for cc, r in rows if cc == c and np.isfinite(r[0][k])] for c in ("benign", "malignant")}
        a = auc(v["malignant"], v["benign"])
        a = a if ABOVE_IS_CANCER[k] > 0 else 1 - a
        err = np.array([abs(r[1][k] - r[0][k]) for _, r in rows])
        spread = np.nanstd([r[0][k] for _, r in rows])
        print(f"| {k} | {np.median(v['benign']):.3f} | {np.median(v['malignant']):.3f} | {a:.2f} "
              f"| {100 * np.nanmedian(err) / spread:.0f}% |")
    print("\nAUC: 0.5 = no difference, 1 = the sign always points to the right class.")


# ------------------------------------------------------------------ main

def jobs(which):
    if which == "both":
        return [(f"tumour {t} + probe {p}", f"group:tumour={t},probe={p}") for t in LEVELS for p in LEVELS]
    if which in ("tumour", "probe"):
        return [(f"{which} {v}", f"group:{which}={v}") for v in LEVELS]
    return jobs("tumour") + jobs("probe") + [(f"both {v}", f"group:tumour={v},probe={v}") for v in LEVELS]


def tables(groups, spread):
    """The two tables of signs.md: size of the change, then direction in each class."""
    n = len(groups[0][1])
    change = {label: {k: 100 * np.array([f[k] - b[k] for _, _, b, f, *_ in rows]) / spread[k] for k in SIGNS}
              for label, rows in groups}
    size = {label: {k: np.nanmedian(np.abs(d[k])) for k in SIGNS} for label, d in change.items()}
    lines = [f"# Do the warps keep the signs? {n} tumour images", "", "**1. Size of the change**", "",
             "| warp | motion (px) | height/width | shadow | shadow lean (deg) |", "|---|---|---|---|---|"]
    flips = {}
    for label, rows in groups:
        flips[label] = sum((b["tallness"] > 1) != (f["tallness"] > 1) for _, _, b, f, *_ in rows)
        lines.append(f"| {label} | {np.median([r[5] for r in rows]):.2f} | {size[label]['tallness']:.0f}% "
                     f"| {size[label]['shadow']:.0f}% | {np.nanmedian([r[4] for r in rows]):.1f} |")
    warps = [label for label, _ in groups[1:]]                  # without the "no warp" row
    most = [f"{k} {max(size[w][k] for w in warps):.0f}%" for k in ("shape", "spikes", "sharpness")]
    lines += ["", "Percentage: size of the change compared with the normal difference between tumours. "
              "Smaller is better, except motion. Close to \"no warp\": no clear change.", "",
              f"Largest change of the other signs: {', '.join(most)}. "
              f"Taller/wider flips: at most {max(flips[w] for w in warps)} of {n}.", "",
              "**2. Direction of the change**", "",
              "| warp | height/width, benign | height/width, malignant | shadow, benign | shadow, malignant |",
              "|---|---|---|---|---|"]
    for label, rows in groups:
        cls, cells = np.array([r[1] for r in rows]), []
        for k in ("tallness", "shadow"):
            m = [np.nanmedian(change[label][k][cls == c]) if (cls == c).any() else np.nan for c in ("benign", "malignant")]
            text = ["-" if np.isnan(v) else f"{round(v):+d}%" if round(v) else "0%" for v in m]
            cells += [f"**{t}**" for t in text] if abs(m[0] - m[1]) >= 10 else text
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + ["", "Minus: flatter, or a darker shadow. Bold: the classes differ by 10 points or more.", ""]


def worst_pictures(path, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(records), figsize=(2.7 * len(records), 6), layout="constrained", squeeze=False)
    for j, (sign, label, stem, a, b, r) in enumerate(records):
        for x, pic, m, v in ((ax[0, j], r["rgb"], r["mask"], a), (ax[1, j], r["keep"][0]["warped"], r["keep"][0]["wmask"], b)):
            x.imshow(pic)
            x.contour(m.astype(float), [0.5], colors="#ffd400", linewidths=0.8)
            x.axis("off")
            x.set_title(f"{sign} {v:.2f}", fontsize=9)
        ax[0, j].set_title(f"{stem}, original\n{sign} {a:.2f}", fontsize=9)
        ax[1, j].set_title(f"{label}\n{sign} {b:.2f}", fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="?", default="all", choices=("all", "tumour", "probe", "both"))
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--images", type=int, default=24)
    ap.add_argument("--stems")
    ap.add_argument("--name")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.test:
        return test()
    images = choose(a.images)
    if a.stems:
        known = dict(pool())
        wanted = [s.strip() for s in a.stems.split(",")]
        if missing := [s for s in wanted if s not in known]:
            ap.error(f"not a tumour image in data/pool.csv: {', '.join(missing)}")
        images = [(s, known[s]) for s in wanted]
    out = os.path.join(HERE, "results", a.name or f"signs_{a.which}")
    os.makedirs(out, exist_ok=True)

    # the normal spread of each sign, always over all tumour images, so runs can be compared
    everyone = [no_warp(s)[0] for s, _ in pool()]
    spread = {k: float(np.nanstd([e[k] for e in everyone])) for k in SIGNS}

    todo = [("random warp (now)", "baseline")] + jobs(a.which)
    tasks = [{"term": t, "stem": s, "cls": c, "data_dir": DATA, "n_warps": 1, "seed_base": 0, "n_iter": 5000,
              "keep": 1} for _, t in todo for s, c in images]
    print(f"{len(tasks)} warps on {a.workers} worker(s), about 5 to 10 seconds each per worker")
    t0, done = time.time(), []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(run_image, tasks), 1):
            done.append(r)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f} s", flush=True)

    n = len(images)
    groups = [("no warp (error)", [(s, c, *no_warp(s), None) for s, c in images])]
    groups += [(label, [(s, c, *before_after(r), r) for (s, c), r in zip(images, done[k * n:(k + 1) * n])])
               for k, (label, _) in enumerate(todo)]

    with open(os.path.join(out, "signs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["warp", "stem", "class", "motion_px", "lean_deg"] + [f"{k}_{t}" for k in SIGNS for t in ("before", "after")])
        for label, rows in groups:
            w.writerows([label, s, c, f"{d:.3f}", f"{lean:.3f}"] + [f"{v[k]:.4f}" for k in SIGNS for v in (b, f)]
                        for s, c, b, f, lean, d, _ in rows)

    lines = tables(groups, spread)
    with open(os.path.join(out, "signs.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    records = []
    for k in SIGNS:                                             # the biggest change among the new warps
        best = max(((abs(f[k] - b[k]), label, s, b[k], f[k], r) for label, rows in groups[2:]
                    for s, _, b, f, _, _, r in rows if np.isfinite(f[k] - b[k])), key=lambda t: t[0])
        records.append((k, *best[1:]))
    worst_pictures(os.path.join(out, "worst.png"), records)
    print("Results are at " + out)


if __name__ == "__main__":
    main()
