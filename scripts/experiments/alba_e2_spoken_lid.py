# %% [markdown]
# # ALBA E2: spoken-language ID for every archived item (GPU; local archive; no human annotation)
#
# Runs Meta's MMS language-ID model on a 30 s window of each item's audio (10% of the way in, past jingles), plus a second window
# from the middle of long programmes (> 5 min). Audio is decoded locally with ffmpeg (never over HTTPS), mono 16 kHz.
#   Step 0: checks the model's label set covers every service's language (stops if not; try a bigger MMS-LID model then)
#   Step 1 (resumable, GPU): label + probability per window -> alba/results/e2/parts/*.parquet
#   Step 2: per-item label (both windows agree -> that language; disagree -> "mixed"; quiet -> "silence"),
#           release/spoken_lid.parquet, and the SEND THIS BACK summary per service
# Shared GPU: falls back to smaller batches on out-of-memory; set DEVICE = "cpu" if the GPU is busy (much slower).

# %%
print("alba_e2_spoken_lid version 1 (28 Oct 2026, 02:45)")
# ===================== CONFIG =====================
from pathlib import Path
import os
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
ARCHIVE = ROOT / "video_archive" / "voa"
OUT = ROOT / "alba" / "results" / "e2"
MODEL = "facebook/mms-lid-256"          # bigger label sets: facebook/mms-lid-512, -1024, -2048, -4017
DEVICE = "cuda"                         # or "cpu"
BATCH = 16                              # windows per GPU batch (halved automatically on out-of-memory)
WINDOW_S = 30
SECOND_WINDOW_OVER_S = 300              # long programmes get a second window from the middle
SILENCE_RMS = 0.003                     # windows quieter than this are labelled "silence"
N_DECODE = min(8, max(2, (os.cpu_count() or 4) // 4))   # parallel ffmpeg decoders feeding the GPU
PART_EVERY = 2000                       # windows per saved part (resume granularity)
# what counts as "the service's language" (ISO 639-3 as used by MMS; several codes per language where MMS splits them)
EXPECTED = {"amh": {"amh"}, "bam": {"bam"}, "hau": {"hau"}, "kin+run": {"kin", "run"}, "lin": {"lin"},
            "orm": {"orm", "gaz", "hae", "gax"}, "sna+nde": {"sna", "nde"}, "som": {"som"}, "swa": {"swh", "swa", "swc"},
            "tir": {"tir"}}
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import time, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
(OUT / "parts").mkdir(parents=True, exist_ok=True)
SR = 16000

# %% [markdown]
# ## Step 0: model and label coverage

# %%
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
if DEVICE == "cuda" and not torch.cuda.is_available(): DEVICE = "cpu"; print("no GPU visible; using CPU")
fe = AutoFeatureExtractor.from_pretrained(MODEL)
model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL).to(DEVICE).eval()
if DEVICE == "cuda": model = model.half()
labels = model.config.id2label
codes = {v for v in labels.values()}
print(f"{MODEL}: {len(codes)} languages; device {DEVICE}")
missing = {s: sorted(e) for s, e in EXPECTED.items() if not (e & codes)}
print("service languages covered:", {s: sorted(e & codes) for s, e in EXPECTED.items()})
print("English/French in labels:", "eng" in codes, "fra" in codes)
if missing:
    raise SystemExit(f"STOP: {MODEL} has no label for {missing}. Set MODEL to a bigger MMS-LID model (e.g. facebook/mms-lid-1024) and rerun.")

# %% [markdown]
# ## Step 1: windows and inference (resumable)

# %%
M = pd.read_parquet(MANIFEST)
A = M[M.keep & M.availability.astype(str).isin(["archived", "recovered_wayback"]) & (M.kind.astype(str) != "video_no_audio")].copy()
A["path"] = A.file                      # the main file: video for short items, Opus audio for long ones
rows = []
for r in A.itertuples():
    d = float(r.duration_s) if r.duration_s == r.duration_s and r.duration_s else 60.0
    s1 = min(max(5.0, 0.1 * d), max(0.0, d - WINDOW_S))
    rows.append((r.video_id, r.service, r.path, 1, round(s1, 1)))
    if d > SECOND_WINDOW_OVER_S: rows.append((r.video_id, r.service, r.path, 2, round(d / 2, 1)))
W = pd.DataFrame(rows, columns=["video_id", "service", "path", "window", "start_s"])
done = set()
for f in (OUT / "parts").glob("part_*.parquet"):
    p = pd.read_parquet(f, columns=["video_id", "window"]); done |= set(zip(p.video_id, p.window))
todo = W[[k not in done for k in zip(W.video_id, W.window)]].reset_index(drop=True)
print(f"{len(A):,} items, {len(W):,} windows ({len(W) * WINDOW_S / 3600:,.0f} h of audio); {len(todo):,} to do")

def decode(row):
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(row.start_s), "-t", str(WINDOW_S), "-i", str(ARCHIVE / row.path),
                        "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, timeout=300)
    x = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return x

@torch.inference_mode()
def classify(waves):
    global BATCH
    out = []
    i = 0
    while i < len(waves):
        chunk = waves[i:i + BATCH]
        try:
            inp = fe(chunk, sampling_rate=SR, padding=True, return_tensors="pt", return_attention_mask=True)
            inp = {k: (v.to(DEVICE).half() if (DEVICE == "cuda" and v.dtype == torch.float32) else v.to(DEVICE)) for k, v in inp.items()}
            prob = torch.softmax(model(**inp).logits.float(), dim=-1).cpu().numpy()
            out.append(prob); i += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if BATCH == 1: raise
            BATCH = max(1, BATCH // 2); print(f"  out of GPU memory: batch -> {BATCH}", flush=True)
    return np.concatenate(out) if out else np.zeros((0, len(labels)))

k = len(list((OUT / "parts").glob("part_*.parquet"))); t0 = time.time(); n_done = 0
with ThreadPoolExecutor(N_DECODE) as ex:
    for s in range(0, len(todo), PART_EVERY):
        part = todo.iloc[s:s + PART_EVERY]
        waves = list(ex.map(decode, part.itertuples()))
        rms = np.array([float(np.sqrt(np.mean(w ** 2))) if len(w) else 0.0 for w in waves])
        ok = (rms >= SILENCE_RMS) & np.array([len(w) >= SR * 3 for w in waves])
        res = pd.DataFrame({"video_id": part.video_id.values, "window": part.window.values, "start_s": part.start_s.values,
                            "seconds": [len(w) / SR for w in waves], "rms": rms.round(5), "lid": "silence", "p": np.nan,
                            "lid2": None, "p2": np.nan})
        idx = np.flatnonzero(ok)
        for b in range(0, len(idx), 256):                    # keeps host memory small
            sel = idx[b:b + 256]
            prob = classify([waves[j] for j in sel])
            top = np.argsort(-prob, axis=1)[:, :2]
            res.loc[sel, "lid"] = [labels[t] for t in top[:, 0]]
            res.loc[sel, "p"] = prob[np.arange(len(sel)), top[:, 0]].round(4)
            res.loc[sel, "lid2"] = [labels[t] for t in top[:, 1]]
            res.loc[sel, "p2"] = prob[np.arange(len(sel)), top[:, 1]].round(4)
        res.to_parquet(OUT / "parts" / f"part_{k:04d}.parquet", index=False); k += 1
        n_done += len(part); el = time.time() - t0
        print(f"  {n_done:,}/{len(todo):,} windows ({el / 60:.0f} min, {n_done / max(el, 1):.1f}/s; batch {BATCH})", flush=True)

# %% [markdown]
# ## Step 2: per-item label and summary

# %%
R = pd.concat([pd.read_parquet(f) for f in (OUT / "parts").glob("part_*.parquet")], ignore_index=True).drop_duplicates(["video_id", "window"], keep="last")
w1 = R[R.window == 1].set_index("video_id"); w2 = R[R.window == 2].set_index("video_id")
I = A.reindex(columns=["video_id", "service", "duration_s", "spoken_lang_sample"]).set_index("video_id").join(w1[["lid", "p", "lid2", "p2"]]).join(
    w2[["lid", "p"]].rename(columns={"lid": "lid_w2", "p": "p_w2"}))
both = I.lid_w2.notna()
I["spoken_lang"] = I.lid
I.loc[both & (I.lid != I.lid_w2) & (I.lid != "silence") & (I.lid_w2 != "silence"), "spoken_lang"] = "mixed"
I.loc[both & (I.lid == "silence"), "spoken_lang"] = I.lid_w2
I["expected"] = [lg in EXPECTED.get(s, set()) for lg, s in zip(I.spoken_lang, I.service)]
I["confident"] = I.p.fillna(0) >= 0.5
I.reset_index().to_parquet(ROOT / "release" / "spoken_lid.parquet", index=False)

# %% [markdown]
# # SEND THIS BACK

# %%
print(f"model {MODEL}; {len(I):,} items labelled ({int(I.lid.isna().sum())} without a result yet)")
def share(s, x): return round(100 * (s == x).mean(), 1)
S = I.groupby("service").agg(items=("spoken_lang", "size"), expected=("expected", "mean"), confident=("confident", "mean"),
                             eng=("spoken_lang", lambda s: share(s, "eng")), fra=("spoken_lang", lambda s: share(s, "fra")),
                             mixed=("spoken_lang", lambda s: share(s, "mixed")), silence=("spoken_lang", lambda s: share(s, "silence")))
S["expected"] = (100 * S.expected).round(1); S["confident"] = (100 * S.confident).round(1)
S.loc["total"] = [len(I), round(100 * I.expected.mean(), 1), round(100 * I.confident.mean(), 1), share(I.spoken_lang, "eng"),
                  share(I.spoken_lang, "fra"), share(I.spoken_lang, "mixed"), share(I.spoken_lang, "silence")]
print("=== by service (% of items) ==="); print(S.to_string())
print("\n=== top 5 spoken labels per service ===")
top = I.groupby("service").spoken_lang.value_counts(normalize=True).mul(100).round(1).groupby(level=0).head(5)
print(top.to_string())
print("\n=== long programmes: do the two windows agree? ===")
L = I[both]; print(f"{len(L):,} long items; same label in both windows: {100 * (L.lid == L.lid_w2).mean():.1f}%; "
                    f"mixed: {100 * (L.spoken_lang == 'mixed').mean():.1f}%")
print("\n=== confusions inside a service (label = another of our languages) ===")
ours = set().union(*EXPECTED.values())
C = I[~I.expected & I.spoken_lang.isin(ours)]
print(C.groupby("service").spoken_lang.value_counts().groupby(level=0).head(3).to_string() if len(C) else "none")
if I.spoken_lang_sample.notna().any():
    s = I[I.spoken_lang_sample.notna()]
    print(f"\nagreement with the earlier sample check ({len(s)} items): {100 * (s.spoken_lang == s.spoken_lang_sample).mean():.1f}%")
print("\nprobability of the top label (all items):", I.p.describe(percentiles=[.1, .25, .5]).round(3).to_dict())
print("saved:", ROOT / "release" / "spoken_lid.parquet")
