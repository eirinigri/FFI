"""
Purged official split: leakage-free evaluation on the unchanged official FIv2 test set.

Every official training/validation clip whose source video appears in the official
test set is removed (3,114 train / 1,052 val / 2,000 test clips; all 3,060 videos kept).
Reproduces the purged-official numbers in the thesis (Tables 5.2, 5.3, conformal table, 5.8):
seed stability, per-trait metrics, video-cluster bootstrap, split conformal, a same-size
random-subset control, and a max-data variant.

Usage: python scripts/purged_official_split.py
Writes data/manifests/purged_official_manifest.csv and results/purged_official_split/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "purged_official_split"
TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
KW = dict(learning_rate=0.05, depth=6, loss_function="RMSE", verbose=0, allow_writing_files=False)
lines = []


def say(s=""):
    print(s)
    lines.append(str(s))


def ccc(y, p):
    return 2 * np.mean((y - y.mean()) * (p - p.mean())) / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def macro(Y, P):
    return np.mean([ccc(Y[:, i], P[:, i]) for i in range(5)])


def q_hat(s, alpha=0.1):
    n = len(s)
    return np.quantile(s, min(np.ceil((n + 1) * (1 - alpha)) / n, 1), method="higher")


def fit(X, y, Xe, ye, seed=42):
    m = CatBoostRegressor(iterations=1000, early_stopping_rounds=50, random_seed=seed, **KW)
    return m.fit(Pool(X, y), eval_set=Pool(Xe, ye), use_best_model=True)


def ci(x):
    return f"[{np.quantile(x, .025):.3f}, {np.quantile(x, .975):.3f}]"


# --- split -------------------------------------------------------------------------------
o = pd.read_csv(REPO / "data/processed/features_official.csv")
cols = [c for c in o if not c.startswith("target_") and c not in ("file", "split")]
base = o.file.map(lambda f: Path(f).name)
o["video_id"] = base.str.replace(r"\.\d+\.(wav|mp4)$", "", regex=True)
o["clip_stem"] = base.str.replace(r"\.mp4$", ".wav", regex=True)
S = {w: o.split.isin(n) for w, n in {"train": ["train", "training"], "val": ["validation"], "test": ["test", "testing"]}.items()}
test_videos = set(o[S["test"]].video_id)
o["purged_split"] = np.select(
    [S["test"], S["train"] & ~o.video_id.isin(test_videos), S["val"] & ~o.video_id.isin(test_videos)],
    ["test", "train", "validation"], "dropped")
kept = o[o.purged_split != "dropped"]
assert not set(kept[kept.purged_split != "test"].video_id) & test_videos  # no test video in train/val
assert kept.video_id.nunique() == o.video_id.nunique()
(REPO / "data/manifests").mkdir(parents=True, exist_ok=True)
o[["clip_stem", "video_id", "split", "purged_split"]].rename(columns={"split": "official_split"}).to_csv(
    REPO / "data/manifests/purged_official_manifest.csv", index=False)
OUT.mkdir(parents=True, exist_ok=True)


def XY(mask):
    return o[mask][cols].values, o[mask][["target_" + t for t in TRAITS]].values


(Xa, Ya), (Xv, Yv), (Xt, Yt) = [XY(o.purged_split == s) for s in ("train", "validation", "test")]
say(f"purged split: train {len(Ya)} / val {len(Yv)} / test {len(Yt)} clips; dropped "
    f"{(o.purged_split == 'dropped').sum()}; videos kept {kept.video_id.nunique()}/{o.video_id.nunique()}")

# --- 1) seed stability -------------------------------------------------------------------
seeds = {s: np.column_stack([fit(Xa, Ya[:, i], Xv, Yv[:, i], s).predict(Xt) for i in range(5)]) for s in (42, 0, 1, 2, 3)}
m = [macro(Yt, P) for P in seeds.values()]
say(f"\n1) macro CCC by CatBoost seed {dict(zip(seeds, np.round(m, 4)))} mean {np.mean(m):.4f} sd {np.std(m, ddof=1):.4f}")

# --- 2) per-trait metrics (seed 42); Neuroticism as stored, metrics are invariant to 1-x ---
P = seeds[42]
L = np.column_stack([CatBoostRegressor().load_model(str(REPO / f"models/official_split/catboost_{t}.cbm")).predict(Xt) for t in TRAITS])
pd.DataFrame(np.column_stack([Yt, P, L]), columns=[f"{k}_{t}" for k in ("true", "purged", "official") for t in TRAITS]) \
    .assign(clip_stem=o[S["test"]].clip_stem.values).to_csv(OUT / "test_predictions.csv", index=False)
say("\n2) seed 42 on the official test set")
say(f"  {'trait':18}{'CCC':>7}{'R2':>7}{'RMSE':>7}{'MAE':>7}{'1-MAE':>7}   leaky official CCC")
for i, t in enumerate(TRAITS):
    e = Yt[:, i] - P[:, i]
    say(f"  {t:18}{ccc(Yt[:, i], P[:, i]):7.3f}{1 - np.mean(e ** 2) / Yt[:, i].var():7.3f}{np.sqrt(np.mean(e ** 2)):7.3f}"
        f"{np.abs(e).mean():7.3f}{1 - np.abs(e).mean():7.3f}   {ccc(Yt[:, i], L[:, i]):.3f}")
e = Yt - P
say(f"  {'macro':18}{macro(Yt, P):7.3f}{np.mean(1 - np.mean(e ** 2, 0) / Yt.var(0)):7.3f}{np.mean(np.sqrt(np.mean(e ** 2, 0))):7.3f}"
    f"{np.abs(e).mean():7.3f}{1 - np.abs(e).mean():7.3f}   {macro(Yt, L):.3f}")
Ya_mean = np.tile(Ya.mean(0), (len(Yt), 1))
say(f"  1-MAE: leaky official {1 - np.abs(Yt - L).mean():.3f}; constant = purged-train mean "
    f"{1 - np.abs(Yt - Ya_mean).mean():.3f}; constant = official-train mean "
    f"{1 - np.abs(Yt - np.tile(XY(S['train'])[1].mean(0), (len(Yt), 1))).mean():.3f}")

# --- 3) video-cluster bootstrap ----------------------------------------------------------
gid = pd.factorize(o[S["test"]].video_id)[0]
members = [np.flatnonzero(gid == k) for k in range(gid.max() + 1)]
rng = np.random.default_rng(42)
B = []
for _ in range(5000):
    j = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
    B.append([macro(Yt[j], P[j]), macro(Yt[j], L[j])] + [ccc(Yt[j, i], P[j, i]) for i in range(5)])
B = np.array(B)
say(f"\n3) video bootstrap B=5000 over {len(members)} test videos: purged macro {ci(B[:, 0])}; leaky - purged {ci(B[:, 1] - B[:, 0])}")
say("   per trait: " + ", ".join(f"{t} {ci(B[:, 2 + i])}" for i, t in enumerate(TRAITS)))

# --- 4) split conformal, alpha 0.1: purged validation halved (seed 42) -------------------
perm = np.random.default_rng(42).permutation(len(Yv))
es, cal = np.sort(perm[: len(Yv) // 2]), np.sort(perm[len(Yv) // 2:])
res = {"constant": [], "virtual ensemble": []}
for i in range(5):
    mdl = fit(Xa, Ya[:, i], Xv[es], Yv[es, i])
    pc, pt = mdl.predict(Xv[cal]), mdl.predict(Xt)

    def ve(Z):
        v = mdl.virtual_ensembles_predict(Z, prediction_type="VirtEnsembles", virtual_ensembles_count=10)
        return np.maximum(np.std(np.asarray(v), axis=1).squeeze(), 1e-6)

    for name, uc, ut in [("constant", np.ones(len(cal)), np.ones(len(Xt))), ("virtual ensemble", ve(Xv[cal]), ve(Xt))]:
        q = q_hat(np.abs(Yv[cal, i] - pc) / uc)
        lo, hi = np.clip(pt - q * ut, 0, 1), np.clip(pt + q * ut, 0, 1)
        res[name].append((((Yt[:, i] >= lo) & (Yt[:, i] <= hi)).mean(), (hi - lo).mean()))
say(f"\n4) conformal alpha=0.1, early stopping n={len(es)}, calibration n={len(cal)} (no test videos)")
for name, v in res.items():
    v = np.array(v)
    say(f"  {name:17} coverage per trait {np.round(v[:, 0], 3)} avg {v[:, 0].mean():.3f}  width avg {v[:, 1].mean():.3f}")

# --- 5) size control: same sizes, random official clips (test-video clips kept) -----------
(Xa0, Ya0), (Xv0, Yv0) = XY(S["train"]), XY(S["val"])
say(f"\n5) same-size random subsets of the official split ({len(Ya)} train / {len(Yv)} val)")
for seed in (0, 1, 2):
    r = np.random.default_rng(seed)
    a, v = r.choice(len(Ya0), len(Ya), replace=False), r.choice(len(Yv0), len(Yv), replace=False)
    Ps = np.column_stack([fit(Xa0[a], Ya0[a, i], Xv0[v], Yv0[v, i]).predict(Xt) for i in range(5)])
    say(f"  subset seed {seed}: official test macro CCC {macro(Yt, Ps):.4f}")

# --- 6) max data: every train+val clip not from a test video; early stopping on a 15% video hold-out
A = o[o.purged_split.isin(["train", "validation"])].reset_index(drop=True)
hold = set(np.random.default_rng(42).choice(A.video_id.unique(), int(.15 * A.video_id.nunique()), replace=False))
h = A.video_id.isin(hold).values
X, Y = A[cols].values, A[["target_" + t for t in TRAITS]].values
Pm, trees = np.zeros_like(Yt), []
for i in range(5):
    n = fit(X[~h], Y[~h, i], X[h], Y[h, i]).tree_count_
    trees.append(n)
    Pm[:, i] = CatBoostRegressor(iterations=n, random_seed=42, **KW).fit(X, Y[:, i]).predict(Xt)
say(f"\n6) max-data: {len(A)} clips ({A.video_id.nunique()} videos), trees {trees}, official test macro CCC {macro(Yt, Pm):.4f}")

(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
