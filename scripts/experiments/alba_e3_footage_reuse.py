# %% [markdown]
# # ALBA E3: how often is the same footage reused across VOA's language services? (CPU only, local archive, descriptive)
#
# Every short archived video (kept as video, <= 5 min; long programmes optional) is sampled at one frame every 2 s. Each frame is
# shrunk to 32x32 grey and turned into a 64-bit perceptual hash (DCT pHash), which survives re-encoding, small crops and most
# on-screen text in a different script. Frames that carry no picture information (black, flat) and the first/last seconds (where
# VOA's logo stings sit) are skipped. Two clips "share footage" when at least MIN_SHARED different frames of each match (Hamming
# distance <= MAX_DIST) and the matches are not boilerplate (a frame matching more than BOILERPLATE_ITEMS clips is a logo/sting).
#   Step 1 (resumable, parallel): hashes -> alba/results/e3/hashes/<service>.parquet
#   Step 2: frame matches via multi-index hashing (4 x 16-bit bands; candidates verified by full Hamming distance)
#   Step 3: clip pairs, per-service shares, the service x service matrix, a sensitivity table, and a QA sheet of matched frames
# Descriptive only (turning shared footage into relevance labels is left to future work). The QA sheet is a sanity check of the method, not annotation.

# %%
print("alba_e3_footage_reuse version 1.1 (28 Oct 2026, 02:20)")
# v1.1: (1) static frames dropped: a frame whose picture recurs >= STATIC_SPAN_S later in the same clip is background (show template,
#       studio set, webcam) - the QA sheet of v1 showed a template match and a static webcam match; (2) temporal coherence: the matched
#       frames of a clip pair must agree on one time offset (+-OFFSET_TOL_S), as re-edited footage does; (3) 24-pair QA sheet; VOA60 share.
#       Step 1 (hashes) is reused as is; only Steps 2-3 rerun.
# ===================== CONFIG =====================
from pathlib import Path
import os
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
ARCHIVE = ROOT / "video_archive" / "voa"
OUT = ROOT / "alba" / "results" / "e3"
INCLUDE_LONG = False        # True = also hash the video of long programmes (about 8,400 h; much slower)
FRAME_EVERY_S = 2
TRIM_S = 4                  # skip the first and last seconds (logo stings, end cards)
MIN_STD = 10                # frames flatter than this (grey-level std, 0-255) are skipped
MAX_DIST = 6                # Hamming distance for two frames to match (64-bit pHash)
MIN_SHARED = 3              # distinct matching frames needed on each side for a clip pair
BOILERPLATE_ITEMS = 30      # a frame that matches more clips than this is treated as a sting/logo and ignored
BUCKET_CAP = 400            # band buckets larger than this are skipped (near-uniform imagery)
STATIC_SPAN_S = 16          # v1.1: a frame that recurs this many seconds later in the same clip is background, not footage
OFFSET_TOL_S = 4            # v1.1: matched frames must agree on the time offset between the two clips within this tolerance
QA_PAIRS = 24
N_PROC = min(16, max(1, (os.cpu_count() or 4) // 2))
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import time, subprocess, collections, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
(OUT / "hashes").mkdir(parents=True, exist_ok=True)

N = 32
_C = np.array([[np.cos(np.pi * (2 * x + 1) * u / (2 * N)) * (np.sqrt(1 / N) if u == 0 else np.sqrt(2 / N)) for x in range(N)] for u in range(N)])
_W = (1 << np.arange(64, dtype=np.uint64))
def phash(frames):
    """frames: (k, 32, 32) uint8 -> (k,) uint64 pHash (8x8 low-frequency DCT block vs its median, DC excluded from the median)"""
    f = frames.astype(np.float64)
    d = np.einsum("ux,kxy,vy->kuv", _C, f, _C)[:, :8, :8].reshape(len(f), 64)
    med = np.median(d[:, 1:], axis=1, keepdims=True)
    return ((d > med).astype(np.uint64) * _W).sum(axis=1).astype(np.uint64)

def popcount(x):
    x = np.ascontiguousarray(x, dtype=np.uint64)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)

def hash_file(args):
    vid, path, dur = args
    try:
        p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-vf",
                            f"fps=1/{FRAME_EVERY_S},scale={N}:{N}:flags=area,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                           capture_output=True, timeout=600)
        raw = np.frombuffer(p.stdout, dtype=np.uint8)
        k = len(raw) // (N * N)
        if k == 0: return vid, None, "no frames"
        fr = raw[: k * N * N].reshape(k, N, N)
        t = np.arange(k) * FRAME_EVERY_S
        dur = dur if dur and dur == dur else k * FRAME_EVERY_S
        keep = (t >= TRIM_S) & (t <= dur - TRIM_S) & (fr.reshape(k, -1).std(axis=1) >= MIN_STD)
        if not keep.any(): return vid, None, "no informative frames"
        h = phash(fr[keep])
        return vid, pd.DataFrame({"video_id": vid, "t": t[keep].astype(np.int32), "h": h}), None
    except Exception as e:
        return vid, None, f"{type(e).__name__}: {str(e)[:80]}"

# %% [markdown]
# ## Step 1: hash the frames (resumable; one parquet per service, written in parts)

# %%
M = pd.read_parquet(MANIFEST)
A = M[M.keep & M.availability.astype(str).isin(["archived", "recovered_wayback"])].copy()
short = A[A.kind.astype(str).isin(["video", "video_no_audio"])].assign(path=lambda d: d.file)
items = short
if INCLUDE_LONG:
    long_ = A[A.get("video_file", pd.Series(index=A.index, dtype=object)).notna()].assign(path=lambda d: d.video_file)
    items = pd.concat([short, long_])
items = items.drop_duplicates("video_id")
print(f"{len(items):,} videos to hash ({items.duration_s.sum() / 3600:,.0f} h){' incl. long programmes' if INCLUDE_LONG else ' (short clips)'}; {N_PROC} processes")
t0 = time.time()
for sv, g in items.groupby("service"):
    sdir = OUT / "hashes" / sv.replace("+", "_"); sdir.mkdir(exist_ok=True)
    done = set()
    for f in sdir.glob("part_*.parquet"): done |= set(pd.read_parquet(f, columns=["video_id"]).video_id)
    errs_f = sdir / "errors.csv"
    if errs_f.exists(): done |= set(pd.read_csv(errs_f).video_id)
    todo = [(r.video_id, str(ARCHIVE / r.path), r.duration_s) for r in g.itertuples() if r.video_id not in done]
    if not todo: print(f"  {sv}: done"); continue
    k = len(list(sdir.glob("part_*.parquet"))); buf, errs, n = [], [], 0
    with ProcessPoolExecutor(N_PROC) as ex:
        for fut in as_completed([ex.submit(hash_file, a) for a in todo]):
            vid, df, err = fut.result(); n += 1
            if df is not None: buf.append(df)
            else: errs.append(dict(video_id=vid, error=err))
            if len(buf) >= 500 or n == len(todo):
                if buf: pd.concat(buf).to_parquet(sdir / f"part_{k:04d}.parquet", index=False); k += 1; buf = []
                if errs: pd.DataFrame(errs).to_csv(errs_f, mode="a", header=not errs_f.exists(), index=False); errs = []
                print(f"  {sv}: {n:,}/{len(todo):,} ({(time.time() - t0) / 60:.0f} min)", flush=True)

# %% [markdown]
# ## Step 2: frame matches (multi-index hashing: any equal 16-bit band -> candidate; verified by full distance)

# %%
H = pd.concat([pd.read_parquet(f).assign(service=f.parent.name.replace("_", "+")) for f in (OUT / "hashes").glob("*/part_*.parquet")],
              ignore_index=True)
H = H[H.video_id.isin(set(items.video_id))].reset_index(drop=True)
H["h"] = H.h.astype(np.uint64)
# v1.1 static frames: the same picture (<= MAX_DIST) again >= STATIC_SPAN_S later in the same clip
HASHED_ALL = H.groupby("service").video_id.nunique()            # denominator: every clip hashed, static or not
H = H.sort_values(["video_id", "t"]).reset_index(drop=True)
static = np.zeros(len(H), dtype=bool)
hv, tv = H.h.values, H.t.values.astype(np.int64)
bounds = np.flatnonzero(np.r_[True, H.video_id.values[1:] != H.video_id.values[:-1], True])
for s0, e0 in zip(bounds[:-1], bounds[1:]):
    if e0 - s0 < 2: continue
    hh, tt = hv[s0:e0], tv[s0:e0]
    d = popcount((hh[:, None] ^ hh[None, :]).ravel()).reshape(len(hh), len(hh))
    far = np.abs(tt[:, None] - tt[None, :]) >= STATIC_SPAN_S
    static[s0:e0] = ((d <= MAX_DIST) & far).any(axis=1)
print(f"static frames dropped: {static.sum():,} of {len(H):,} ({100 * static.mean():.1f}%)")
H = H[~static].drop_duplicates(["video_id", "h"]).reset_index(drop=True)   # one copy of a frame per clip
item_code, item_ids = pd.factorize(H.video_id); svc_code, svc_ids = pd.factorize(H.service)
h = H.h.values; it = item_code.astype(np.int64); sc = svc_code
print(f"{len(H):,} distinct frames from {len(item_ids):,} clips")
pairs = []
for b in range(4):
    key = ((h >> np.uint64(16 * b)) & np.uint64(0xFFFF)).astype(np.int64)
    order = np.argsort(key, kind="stable"); ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], len(ks)]
    for s, e in zip(starts, ends):
        n = e - s
        if n < 2 or n > BUCKET_CAP: continue
        idx = order[s:e]
        i, j = np.triu_indices(n, 1)
        a, c = idx[i], idx[j]
        ok = it[a] != it[c]
        if not ok.any(): continue
        a, c = a[ok], c[ok]
        d = popcount(h[a] ^ h[c])
        ok = d <= max(8, MAX_DIST)                 # kept up to 8 for the sensitivity table; MAX_DIST applies in Step 3
        if ok.any(): pairs.append(np.stack([np.minimum(a[ok], c[ok]), np.maximum(a[ok], c[ok]), d[ok]], axis=1))
    print(f"  band {b + 1}/4 done", flush=True)
F = pd.DataFrame(np.concatenate(pairs) if pairs else np.zeros((0, 3), dtype=np.int64), columns=["fa", "fb", "dist"]).astype(np.int64).drop_duplicates(["fa", "fb"])
F["ia"], F["ib"] = it[F.fa.values], it[F.fb.values]
TT = H.t.values.astype(np.int64)
# boilerplate: frames that match too many different clips
deg = pd.concat([F[["fa", "ib"]].set_axis(["f", "other"], axis=1), F[["fb", "ia"]].set_axis(["f", "other"], axis=1)]).groupby("f").other.nunique()
boiler = set(deg[deg > BOILERPLATE_ITEMS].index)
F["boiler"] = F.fa.isin(boiler) | F.fb.isin(boiler)          # (degree counted on matches up to distance 8)
F.to_parquet(OUT / "frame_matches.parquet", index=False)
print(f"{len(F):,} matching frame pairs; {F.boiler.sum():,} involve boilerplate frames ({len(boiler):,} frames dropped)")

# %% [markdown]
# ## Step 3: clip pairs and the summary

# %%
def clip_pairs(F, max_dist=MAX_DIST, min_shared=MIN_SHARED):
    f = F[~F.boiler & (F.dist <= max_dist)]
    if not len(f): return pd.DataFrame(columns=["ia", "ib", "na", "nb"])
    a, b = np.minimum(f.ia, f.ib), np.maximum(f.ia, f.ib)
    fa = np.where(f.ia <= f.ib, f.fa, f.fb); fb = np.where(f.ia <= f.ib, f.fb, f.fa)
    off = (TT[fb] - TT[fa]) // (2 * OFFSET_TOL_S)                      # v1.1: time offset bin between the two clips
    g = pd.DataFrame({"ia": a, "ib": b, "fa": fa, "fb": fb, "off": off}).groupby(["ia", "ib", "off"]) \
          .agg(na=("fa", "nunique"), nb=("fb", "nunique")).reset_index()
    g["m"] = np.minimum(g.na, g.nb)
    g = g.sort_values("m", ascending=False).drop_duplicates(["ia", "ib"])   # the best-supported offset per clip pair
    return g[(g.na >= min_shared) & (g.nb >= min_shared)][["ia", "ib", "na", "nb", "off"]]
P = clip_pairs(F)
svc_of_item = pd.Series(svc_ids[pd.Series(sc).groupby(it).first().values], index=pd.Series(sc).groupby(it).first().index)
P["a"], P["b"] = item_ids[P.ia], item_ids[P.ib]
P["sa"], P["sb"] = svc_of_item[P.ia].values, svc_of_item[P.ib].values
P["cross"] = P.sa != P.sb
sha = M.set_index("video_id").sha1
P["identical_file"] = sha.reindex(P.a).values == sha.reindex(P.b).values
P[["a", "b", "sa", "sb", "na", "nb", "cross", "identical_file"]].to_parquet(OUT / "clip_pairs.parquet", index=False)

hashed = HASHED_ALL
cross_items = pd.concat([P[P.cross][["a", "sa"]].set_axis(["v", "s"], axis=1), P[P.cross][["b", "sb"]].set_axis(["v", "s"], axis=1)]).drop_duplicates()
within_items = pd.concat([P[~P.cross][["a", "sa"]].set_axis(["v", "s"], axis=1), P[~P.cross][["b", "sb"]].set_axis(["v", "s"], axis=1)]).drop_duplicates()
S = pd.DataFrame({"clips_hashed": hashed, "share_with_other_service": cross_items.groupby("s").v.nunique(),
                  "reused_within_service": within_items.groupby("s").v.nunique()}).fillna(0).astype(int)
S["pct_cross"] = (100 * S.share_with_other_service / S.clips_hashed).round(1)
S["pct_within"] = (100 * S.reused_within_service / S.clips_hashed).round(1)
S.loc["total"] = [S.clips_hashed.sum(), cross_items.v.nunique(), within_items.v.nunique(),
                  round(100 * cross_items.v.nunique() / S.clips_hashed.sum(), 1), round(100 * within_items.v.nunique() / S.clips_hashed.sum(), 1)]
# service x service: clips of the row service that share footage with at least one clip of the column service
both = pd.concat([P[P.cross][["a", "sa", "sb"]].set_axis(["v", "row", "col"], axis=1), P[P.cross][["b", "sb", "sa"]].set_axis(["v", "row", "col"], axis=1)])
MX = both.drop_duplicates().pivot_table(index="row", columns="col", values="v", aggfunc="nunique", fill_value=0)
MXp = (100 * MX.div(hashed.reindex(MX.index), axis=0)).round(1)
S.to_csv(OUT / "e3_by_service.csv"); MX.to_csv(OUT / "e3_service_matrix_counts.csv"); MXp.to_csv(OUT / "e3_service_matrix_pct.csv")
sens = pd.DataFrame([dict(max_dist=d, min_shared=m, clip_pairs=int((cp := clip_pairs(F, d, m)).shape[0]),
                          cross_pairs=int((svc_of_item[cp.ia].values != svc_of_item[cp.ib].values).sum()))
                     for d in (4, 6, 8) for m in (2, 3, 5)])
sens.to_csv(OUT / "e3_sensitivity.csv", index=False)

# QA sheet: 12 random cross-service pairs, the best-matching frame of each side
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    q = P[P.cross & ~P.identical_file].sample(min(QA_PAIRS, int((P.cross & ~P.identical_file).sum())), random_state=1)
    fr = F[~F.boiler].sort_values("dist")
    fig, axes = plt.subplots(len(q), 2, figsize=(4, 1.6 * max(len(q), 1)), squeeze=False)
    for row, r in zip(axes, q.itertuples()):
        m = fr[((fr.ia == r.ia) & (fr.ib == r.ib)) | ((fr.ia == r.ib) & (fr.ib == r.ia))].iloc[0]
        for ax, fi in zip(row, (m.fa, m.fb)):
            vid, t = H.video_id.iat[fi], int(H.t.iat[fi])
            path = ARCHIVE / items.set_index("video_id").path[vid]
            img = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                                  "-vf", "scale=160:90", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
            if len(img) == 160 * 90 * 3: ax.imshow(np.frombuffer(img, np.uint8).reshape(90, 160, 3))
            ax.set_title(f"{svc_of_item[it[fi]]} {vid} t={t}s", fontsize=5); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "e3_qa_sheet.png", dpi=200)
except Exception as e:
    print("QA sheet skipped:", type(e).__name__, str(e)[:100])

# %% [markdown]
# # SEND THIS BACK

# %%
print(f"settings: frame every {FRAME_EVERY_S}s, trim {TRIM_S}s, MAX_DIST {MAX_DIST}, MIN_SHARED {MIN_SHARED}, boilerplate > {BOILERPLATE_ITEMS} clips")
errs = pd.concat([pd.read_csv(f) for f in (OUT / "hashes").glob("*/errors.csv")]) if any((OUT / "hashes").glob("*/errors.csv")) else pd.DataFrame(columns=["error"])
print(f"clips hashed {int(HASHED_ALL.sum()):,} ({H.video_id.nunique():,} with non-static footage); skipped {len(errs):,}", errs.error.str[:30].value_counts().head(4).to_dict())
print(f"clip pairs sharing footage: {len(P):,} ({int(P.cross.sum()):,} across services, {int(P.identical_file.sum()):,} byte-identical files)")
print("\n=== by service ==="); print(S.to_string())
print("\n=== % of the row service's clips that share footage with the column service ==="); print(MXp.to_string())
print("\n=== sensitivity (clip pairs) ==="); print(sens.to_string(index=False))
T = M.set_index("video_id").title.fillna("")
v60 = lambda ids: T.reindex(ids).str.contains(r"VOA\s?60", case=False).values
C = P[P.cross].copy(); C["v60"] = v60(C.a) | v60(C.b)
C["s1"], C["s2"] = np.minimum(C.sa, C.sb), np.maximum(C.sa, C.sb)
print(f"\ncross-service pairs involving a VOA60 bulletin: {C.v60.mean():.0%}")
print(C.groupby(["s1", "s2"]).agg(pairs=("v60", "size"), voa60=("v60", "mean")).round(2).sort_values("pairs", ascending=False).head(15).to_string())
ex = P[P.cross & ~P.identical_file].head(5).merge(M[["video_id", "title"]].rename(columns={"video_id": "a", "title": "title_a"}), on="a") \
       .merge(M[["video_id", "title"]].rename(columns={"video_id": "b", "title": "title_b"}), on="b")
print("\nexamples:"); print(ex[["sa", "title_a", "sb", "title_b", "na", "nb"]].to_string(index=False, max_colwidth=45))
print("\nsaved to", OUT, "(look at e3_qa_sheet.png: each row should show the same footage twice)")
