# %% [markdown]
# # ALBA E4: title-to-audio retrieval baseline through an ASR cascade (GPU; no reference transcripts, no human annotation)
#
# Shows the speech is usable as is and gives later work a reference point. For each service:
#   Step 1 (GPU, resumable): MMS-1b-all transcribes one minute of audio per item (language adapter per service).
#   Step 2: each item's TITLE is a query; the pool is the transcripts of the sampled items of the same service; the target is the
#           item's own transcript. Models: BM25 on words, BM25 on character 3-5-grams (robust to ASR spelling), mE5-large (dense),
#           random. Metrics: MRR@10, R@1, R@10. ASR quality is only shown indirectly (no reference transcripts exist).
# Sample: up to N_PER_SERVICE items per service whose title is unique within the service and has >= 2 words (repeated titles such
# as "VOA Tigrinya broadcast" cannot identify one item). Results are also split by title language and by spoken-language group (E2).

# %%
print("alba_e4_title_audio_retrieval version 1 (28 Oct 2026, 08:30)")
# ===================== CONFIG =====================
from pathlib import Path
import os
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
SPOKEN = ROOT / "release" / "spoken_lid.parquet"
ARCHIVE = ROOT / "video_archive" / "voa"
OUT = ROOT / "alba" / "results" / "e4"
ASR_MODEL = "facebook/mms-1b-all"
DENSE_MODEL = "intfloat/multilingual-e5-large"
DEVICE = "cuda"
N_PER_SERVICE = 2000
CLIP_S = 60
ASR_BATCH = 8                     # halved automatically on out-of-memory
N_DECODE = min(8, max(2, (os.cpu_count() or 4) // 4))
ASR_LANG = {"amh": ["amh"], "bam": ["bam"], "hau": ["hau"], "kin+run": ["kin", "run"], "lin": ["lin"], "orm": ["orm", "gaz", "hae"],
            "sna+nde": ["sna", "nde"], "som": ["som"], "swa": ["swh", "swa"], "tir": ["tir"]}
SERVICE_TITLE_LANG = {"amh": {"amh"}, "bam": {"bam"}, "hau": {"hau"}, "kin+run": {"kin", "run"}, "lin": {"lin"}, "orm": {"orm", "gaz", "hae"},
                      "sna+nde": {"sna", "nde"}, "som": {"som"}, "swa": {"swh", "swa", "swc"}, "tir": {"tir"}}
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import re, time, subprocess, unicodedata
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
(OUT / "transcripts").mkdir(parents=True, exist_ok=True)
SR = 16000

# %% [markdown]
# ## Sample

# %%
M = pd.read_parquet(MANIFEST)
A = M[M.keep & M.availability.astype(str).isin(["archived", "recovered_wayback"]) & (M.kind.astype(str) != "video_no_audio")].copy()
A["title"] = A.title.fillna("").str.strip()
A = A[A.title.str.split().str.len() >= 2]
A["tnorm"] = A.title.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
A = A[A.groupby(["service", "tnorm"]).video_id.transform("size") == 1]           # titles unique within the service
S_ = A.sample(frac=1, random_state=0).groupby("service").head(N_PER_SERVICE).sort_values(["service", "video_id"])
print(f"sample: {len(S_):,} items;", S_.service.value_counts().sort_index().to_dict())

# %% [markdown]
# ## Step 1: ASR (one minute per item, resumable per service)

# %%
import torch
from transformers import Wav2Vec2ForCTC, AutoProcessor
if DEVICE == "cuda" and not torch.cuda.is_available(): DEVICE = "cpu"; print("no GPU visible; using CPU (slow)")
proc = AutoProcessor.from_pretrained(ASR_MODEL)
asr = Wav2Vec2ForCTC.from_pretrained(ASR_MODEL).to(DEVICE).eval()        # kept in fp32 so language adapters load cleanly; autocast below
avail = set(proc.tokenizer.vocab.keys())
LANG = {s: next((c for c in cs if c in avail), None) for s, cs in ASR_LANG.items()}
print("ASR adapters used:", LANG)

def decode(r):
    d = float(r.duration_s) if r.duration_s == r.duration_s and r.duration_s else CLIP_S
    st = min(max(3.0, 0.03 * d), max(0.0, d - CLIP_S))
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{st:.1f}", "-t", str(CLIP_S), "-i", str(ARCHIVE / r.file),
                        "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, timeout=300)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0

@torch.inference_mode()
def transcribe(waves):
    global ASR_BATCH
    out, i = [], 0
    while i < len(waves):
        chunk = [w if len(w) >= SR else np.zeros(SR, np.float32) for w in waves[i:i + ASR_BATCH]]
        try:
            inp = proc(chunk, sampling_rate=SR, padding=True, return_tensors="pt").to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                ids = asr(**inp).logits.argmax(-1)
            out += proc.batch_decode(ids); i += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if ASR_BATCH == 1: raise
            ASR_BATCH = max(1, ASR_BATCH // 2); print(f"  out of GPU memory: ASR batch -> {ASR_BATCH}", flush=True)
    return out

t0 = time.time()
with ThreadPoolExecutor(N_DECODE) as ex:
    for svc, g in S_.groupby("service"):
        f = OUT / "transcripts" / f"{svc.replace('+', '_')}.parquet"
        have = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["video_id", "transcript"])
        todo = g[~g.video_id.isin(set(have.video_id))]
        if not len(todo): print(f"  {svc}: done"); continue
        if LANG[svc] is None: print(f"  {svc}: no ASR adapter, skipped"); continue
        proc.tokenizer.set_target_lang(LANG[svc]); asr.load_adapter(LANG[svc])
        for s in range(0, len(todo), 200):
            part = todo.iloc[s:s + 200]
            waves = list(ex.map(decode, part.itertuples()))
            have = pd.concat([have, pd.DataFrame({"video_id": part.video_id.values, "transcript": transcribe(waves)})], ignore_index=True)
            have.to_parquet(f, index=False)
            print(f"  {svc} ({LANG[svc]}): {len(have):,}/{len(g):,} ({(time.time() - t0) / 60:.0f} min)", flush=True)
del asr; torch.cuda.empty_cache() if DEVICE == "cuda" else None

# %% [markdown]
# ## Step 2: retrieval

# %%
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoTokenizer, AutoModel
T = pd.concat([pd.read_parquet(f) for f in (OUT / "transcripts").glob("*.parquet")], ignore_index=True)
D = S_.merge(T, on="video_id", how="inner")
D["transcript"] = D.transcript.fillna("").str.strip()
sp = pd.read_parquet(SPOKEN, columns=["video_id", "spoken_group"]) if SPOKEN.exists() else pd.DataFrame(columns=["video_id", "spoken_group"])
D = D.merge(sp, on="video_id", how="left")
def norm(s): return unicodedata.normalize("NFC", s).lower()

def bm25(queries, docs, analyzer, ngram, k1=1.2, b=0.75):
    cv = CountVectorizer(analyzer=analyzer, ngram_range=ngram, token_pattern=r"(?u)\b\w+\b", lowercase=True, min_df=1)
    X = cv.fit_transform(docs).tocsr().astype(np.float32)
    N = X.shape[0]; df = np.asarray((X > 0).sum(0)).ravel()
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(1)).ravel(); avg = dl.mean() if dl.mean() > 0 else 1.0
    X = X.tocoo(); denom = X.data + k1 * (1 - b + b * dl[X.row] / avg)
    W = X.copy(); W.data = (X.data * (k1 + 1) / denom) * idf[X.col]
    Q = (cv.transform(queries) > 0).astype(np.float32)
    return (Q @ W.tocsr().T).toarray()

tok = AutoTokenizer.from_pretrained(DENSE_MODEL); enc = AutoModel.from_pretrained(DENSE_MODEL).to(DEVICE).eval()
if DEVICE == "cuda": enc = enc.half()
@torch.inference_mode()
def embed(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)

def metrics(S):
    gold = np.diag(S)
    rank = (S > gold[:, None]).sum(1) + 1 + 0.5 * ((S == gold[:, None]).sum(1) - 1)     # ties split evenly
    return rank

rows, per_item = [], []
for svc, g in D.groupby("service"):
    g = g.reset_index(drop=True); q = [norm(t) for t in g.title]; d = [norm(t) for t in g.transcript]
    n = len(g)
    ranks = {"BM25 words": metrics(bm25(q, d, "word", (1, 1))),
             "BM25 char 3-5": metrics(bm25(q, d, "char_wb", (3, 5))),
             "mE5-large": metrics(embed(["query: " + x for x in q]) @ embed(["passage: " + x for x in d]).T)}
    for name, r in ranks.items():
        per_item.append(pd.DataFrame({"video_id": g.video_id, "service": svc, "model": name, "rank": r}))
    rnd = np.mean([1 / k for k in range(1, 11)]) * 10 / n                               # expected MRR@10 of a random ranking
    for name, r in ranks.items():
        rows.append(dict(service=svc, model=name, n=n, MRR10=np.mean(np.where(r <= 10, 1 / r, 0)), R1=np.mean(r <= 1), R10=np.mean(r <= 10)))
    rows.append(dict(service=svc, model="random", n=n, MRR10=rnd, R1=1 / n, R10=min(1, 10 / n)))
R = pd.DataFrame(rows); R.to_csv(OUT / "e4_results.csv", index=False)
P = pd.concat(per_item).merge(D[["video_id", "lid_title", "spoken_group"]] if "lid_title" in D else D[["video_id", "spoken_group"]], on="video_id", how="left")
P.to_parquet(OUT / "e4_ranks.parquet", index=False)

# %% [markdown]
# # SEND THIS BACK

# %%
print(f"ASR adapters: {LANG}; {len(D):,} items with transcripts")
asr_stats = D.assign(chars=D.transcript.str.len(), empty=D.transcript.str.len() < 5).groupby("service").agg(
    items=("video_id", "size"), median_chars=("chars", "median"), empty_pct=("empty", lambda s: round(100 * s.mean(), 1)))
print("=== ASR output (1 min of audio per item) ==="); print(asr_stats.to_string())
print("\n=== title -> own audio, within service (MRR@10 / R@1 / R@10) ===")
W = R.pivot_table(index="service", columns="model", values="MRR10").round(3)
W.loc["mean"] = W.mean().round(3); print("MRR@10:"); print(W.to_string())
print("R@10:"); W10 = R.pivot_table(index="service", columns="model", values="R10").round(3); W10.loc["mean"] = W10.mean().round(3); print(W10.to_string())
P["rr"] = np.where(P["rank"] <= 10, 1 / P["rank"], 0)
if "lid_title" in P:
    P["title_in_service_lang"] = [str(l) in SERVICE_TITLE_LANG.get(s, set()) for l, s in zip(P.lid_title, P.service)]
    P["title_group"] = np.where(P.title_in_service_lang, "service language", np.where(P.lid_title.astype(str).eq("eng"), "English", "other/unknown"))
    print("\n=== MRR@10 by title language (mE5-large and BM25 char) ===")
    print(P[P.model.isin(["mE5-large", "BM25 char 3-5"])].pivot_table(index=["service", "title_group"], columns="model", values="rr", aggfunc="mean").round(3).to_string())
print("\n=== MRR@10 by spoken-language group (E2), all services ===")
print(P.pivot_table(index="spoken_group", columns="model", values="rr", aggfunc="mean").round(3).to_string())
ex = D.sample(min(4, len(D)), random_state=0)
print("\nexamples (title | first 120 chars of transcript):")
for r in ex.itertuples(): print(f"  [{r.service}] {r.title[:70]} | {r.transcript[:120]}")
print("\nsaved to", OUT)
