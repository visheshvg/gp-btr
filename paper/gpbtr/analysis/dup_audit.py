"""Near-duplicate audit of the test sets -> dup_audit.json.

A pair is a near-duplicate when the perceptual hashes (DCT of a 32 x 32 thumbnail) differ in at
most 10 bits and the grayscale correlation is at least 0.95 under any of the 8 rotations and flips.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / "data" / "cache"
OUT = HERE / "dup_audit.json"
HAM_MAX, CORR_MIN = 10, 0.95


def phash(gray: np.ndarray) -> np.uint64:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8].ravel()
    return np.packbits(d > np.median(d[1:])).view(">u8")[0].astype(np.uint64)


def gray64(gray: np.ndarray) -> np.ndarray:
    g = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def variants(gray: np.ndarray):
    for k in range(4):
        r = np.rot90(gray, k)
        yield r
        yield np.fliplr(r)


def load(cache: str, split: str, aug: bool):
    imgs = np.load(CACHE / cache / f"{split}_images.npy", mmap_mode="r")
    ids = list(pd.read_csv(CACHE / cache / f"{split}_meta.csv").image_id)
    H, G = [], []
    for i in range(len(ids)):
        gray = cv2.cvtColor(np.ascontiguousarray(imgs[i]), cv2.COLOR_RGB2GRAY)
        vs = list(variants(gray)) if aug else [gray]
        H.append([phash(v) for v in vs])
        G.append(np.stack([gray64(v) for v in vs]))
    return ids, np.array(H, dtype=np.uint64), np.stack(G)


def popcount(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def match(qids, qH, qG, rids, rH, rG, same: bool = False) -> list[dict]:
    """Query images (all 8 orientations) against reference images (as stored)."""
    out = []
    for i in range(len(qids)):
        d = popcount(qH[i][:, None] ^ rH[None, :, 0])  # (8, n_ref)
        for j in np.where((d <= HAM_MAX).any(0))[0]:
            if same and j <= i:
                continue
            c = float((qG[i] @ rG[j, 0]).max())
            if c >= 0.80:
                out.append({"query": qids[i], "ref": rids[j], "hamming": int(d[:, j].min()), "corr": round(c, 4),
                            "duplicate": c >= CORR_MIN})
    return out


def main() -> None:
    sets = {}
    for name, cache, split, aug in (("train", "isic2018_512", "train", False), ("val", "isic2018_512", "val", False),
                                    ("test", "isic2018_512", "test", True), ("ph2", "ph2_512", "test", True)):
        sets[name] = load(cache, split, aug)
        print(f"hashed {name}: {len(sets[name][0])}", flush=True)
    tr = [np.concatenate([sets[s][k] for s in ("train", "val")]) if k else sets["train"][0] + sets["val"][0]
          for k in range(3)]
    tr_ids = [("train:" if i < len(sets["train"][0]) else "val:") + x for i, x in enumerate(tr[0])]
    test_ids, tH, tG = sets["test"]
    # within the test set, each image in 8 orientations against the others
    within = match(test_ids, tH, tG, test_ids, tH[:, :1], tG[:, :1], same=True)
    allisic = (tr_ids + ["test:" + x for x in test_ids], np.concatenate([tr[1], tH[:, :1]]),
               np.concatenate([tr[2], tG[:, :1]]))
    res = {"about": __doc__.split("\n\n")[0], "rule": f"pHash Hamming <= {HAM_MAX} and 64x64 grayscale correlation "
           f">= {CORR_MIN} (any of 8 orientations)",
           "n": {k: len(v[0]) for k, v in sets.items()},
           "test_vs_trainval": match(test_ids, tH, tG, tr_ids, tr[1], tr[2]),
           "within_test": within,
           "ph2_vs_isic": match(sets["ph2"][0], sets["ph2"][1], sets["ph2"][2], *allisic)}
    for k in ("test_vs_trainval", "within_test", "ph2_vs_isic"):
        dups = [r for r in res[k] if r["duplicate"]]
        res[f"n_{k}"] = len(dups)
        print(f"{k}: {len(res[k])} candidates (corr >= 0.80), {len(dups)} near-duplicates", flush=True)
    excl = sorted({r["query"] for r in res["test_vs_trainval"] if r["duplicate"]})
    res["test_excluded"] = excl
    if excl:
        sys.path.insert(0, str(HERE))
        sys.path.insert(0, str(ROOT / "scripts" / "btr_plan"))
        import robust_gp as R  # noqa: E402
        import btr_eval as E  # noqa: E402
        keep = None
        D = {}
        for g in [R.MAIN] + R.BASELINES:
            zs = [np.load(R.unit_path(g, "isic", s)) for s in R.SEEDS]
            ids = list(zs[0]["ids"])
            keep = np.array([i not in set(excl) for i in ids])
            cols = list(zs[0]["cols"])
            D[g] = {c: np.stack([z["data"][:, cols.index(c)] for z in zs])[:, keep] for c in ("raw_len_nsd2", "pp_len_nsd2")}
        res["without_duplicates"] = {"n_images": int(keep.sum())}
        for c in ("raw_len_nsd2", "pp_len_nsd2"):
            fam = [(b, E.two_level_bootstrap(D[R.MAIN][c], D[b][c])) for b in R.BASELINES]
            res["without_duplicates"][c] = {b: {"diff": t["diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"]}
                                            for b, t in fam}
            print(c, {b: round(t["diff"], 2) for b, t in fam}, flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
