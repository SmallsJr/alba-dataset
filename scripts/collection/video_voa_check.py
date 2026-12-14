# %% [markdown]
# # VOA video: what language is spoken, how clean is the text, how long are the videos?
#
# Reads the crawl manifest (voa_video_manifest.parquet) and does three checks:
# 1. Text language, cleaned: language ID on the title, the description, and the page text with player boilerplate removed (English player
#    messages that repeat across pages), each separately, so we know which text could be paired with each video.
# 2. Spoken language on a sample: for SAMPLE_PER_SERVICE videos per service (agency-credited pages skipped, spread across years), ffmpeg reads
#    60 seconds of audio straight from the video stream (only the bytes needed), and Meta's MMS-LID model names the language. Each audio
#    snippet is deleted right after; only the result is kept. This also shows how many sampled videos actually play.
# 3. Duration spread per service: short clips versus full programmes.

# %%
print("video_voa_check version 1.2 (10 Oct 2026, 09:30)")
# ===================== CONFIG =====================
from pathlib import Path
MANIFEST = Path("./alba_data/video_scoping/voa_manifest/voa_video_manifest.parquet")
SAMPLE_PER_SERVICE = 30
SNIPPET_START_S = 20          # skip the opening jingle
SNIPPET_LEN_S = 60
LID_MODEL = "facebook/mms-lid-4017"   # covers Shona, Ndebele, Kinyarwanda, Kirundi, Hausa, Amharic, Oromo, Tigrinya, Somali, Swahili
USER_AGENT = "ALBA research (University of Southampton; read-only, rate-limited)"
DELAY_S = 2.0                 # between snippet fetches
SEED = 0
SKIP_SNIPPETS = True       # True = reuse voa_check/spoken_language_sample.csv from the last run instead of fetching 240 snippets again
MAX_BYTES = 25_000_000     # first part of each video fetched with requests (the crawl's own HTTP route); ffmpeg then reads that local file
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import os, re, time, shutil, subprocess, tempfile, collections
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
OUT = MANIFEST.parent.parent / "voa_check"; OUT.mkdir(parents=True, exist_ok=True)
M = pd.read_parquet(MANIFEST)
print(f"{len(M):,} video pages")

# %% [markdown]
# ## Step 1: text language, with player boilerplate removed

# %%
KNOWN_UI = re.compile(r"No media source currently available|The code has been copied to your clipboard\.?|The URL has been copied to your clipboard\.?|"
                      r"\bEmbed\b|\bshare\b|Copy link|Download file|Watch more|Click here", re.I)
def chunks(t):
    return [c.strip() for c in re.split(r"(?<=[.!?])\s+", t or "") if c.strip()]
cleaned = []
for svc, g in M.groupby("service"):
    cnt = collections.Counter(c for t in g.text.fillna("") for c in set(chunks(KNOWN_UI.sub(" ", t))))
    common = {c for c, n in cnt.items() if n >= max(20, 0.02 * len(g))}         # repeated on 2%+ of the service's pages = boilerplate
    for i, t in zip(g.index, g.text.fillna("")):
        cleaned.append((i, " ".join(c for c in chunks(KNOWN_UI.sub(" ", t)) if c not in common)))
    print(f"  {svc}: {len(common)} boilerplate sentences removed", (sorted(common, key=len)[:3] if common else ""))
M["text_clean"] = pd.Series(dict(cleaned))
for c in ("title", "description"):    # fall back to the sitemap's own title/description when the page meta was empty
    if f"sm_{c}" in M: M[c] = M[c].where(M[c].fillna("").str.strip() != "", M[f"sm_{c}"])
print("title filled on", f"{100*M.title.fillna('').str.strip().ne('').mean():.0f}%", "of pages; median title words",
      int(M.title.fillna("").str.split().str.len().median()))
M["text_clean_words"] = M.text_clean.str.split().str.len().fillna(0).astype(int)
try: import fasttext
except ImportError: os.system("pip install -q fasttext-wheel || pip install -q fasttext"); import fasttext
from huggingface_hub import hf_hub_download
glot = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
def lid(series):
    s = series.fillna("").str.replace(r"\s+", " ", regex=True).str.slice(0, 600)
    out = pd.Series([None] * len(s), index=s.index, dtype=object); ok = s.str.split().str.len() >= 3
    if ok.any(): out[ok] = [l[0].replace("__label__", "").split("_")[0] for l in glot.predict(s[ok].tolist())[0]]
    return out
for col in ("title", "description", "text_clean"): M[f"lid_{col}"] = lid(M[col])
T = []
for svc, g in M.groupby("service"):
    row = dict(service=svc, pages=len(g), median_clean_words=int(g.text_clean_words.median()))
    for col in ("title", "description", "text_clean"):
        vc = g[f"lid_{col}"].value_counts(normalize=True).head(3)
        row[col] = ", ".join(f"{k} {100*v:.0f}%" for k, v in vc.items())
        row[f"{col}_unchecked"] = f"{100*g[f'lid_{col}'].isna().mean():.0f}%"
    T.append(row)
T = pd.DataFrame(T); T.to_csv(OUT / "text_language.csv", index=False)
M.drop(columns=["text"]).to_parquet(OUT / "voa_manifest_with_text_lid.parquet", index=False)

# %% [markdown]
# ## Step 2: spoken language on a sample (60 s of audio per video, deleted after use)

# %%
if SKIP_SNIPPETS and (OUT / "spoken_language_sample.csv").exists():
    A = pd.read_csv(OUT / "spoken_language_sample.csv"); print("reusing", len(A), "snippet results from the last run")
else:
  assert shutil.which("ffmpeg"), "ffmpeg is needed (conda install -c conda-forge ffmpeg, or apt install ffmpeg)"
  import torch, soundfile as sf
  from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
  dev = "cuda" if torch.cuda.is_available() else "cpu"
  fe = AutoFeatureExtractor.from_pretrained(LID_MODEL)
  model = Wav2Vec2ForSequenceClassification.from_pretrained(LID_MODEL).eval()
  try: model = model.to(dev)
  except RuntimeError: dev = "cpu"; model = model.to(dev)
  print("speech LID model on", dev)
  rng = np.random.default_rng(SEED)
  cand = M[~M.agency_credit.fillna(False).astype(bool) & M.media_url.fillna("").str.match(r"https?://")].copy()   # skip non-URL media values
  cand["yr"] = cand.year.fillna(0)
  S = []
  for svc, g in cand.groupby("service"):
      g = g.sort_values("yr")
      S.append(g.iloc[np.linspace(0, len(g) - 1, min(SAMPLE_PER_SERVICE, len(g))).astype(int)])
  S = pd.concat(S)
  rows, t0 = [], time.time()
  for i, r in enumerate(S.itertuples()):
      rec = dict(service=r.service, url=r.url, media_url=r.media_url, year=r.year, duration_s=r.duration_s, lid_text=r.lid_text_clean)
      with tempfile.TemporaryDirectory() as td:
          wav = Path(td) / "a.wav"
          start = SNIPPET_START_S if (r.duration_s or 0) > SNIPPET_START_S + 30 else 0
          cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-user_agent", USER_AGENT, "-ss", str(start), "-t", str(SNIPPET_LEN_S),
                 "-i", r.media_url, "-vn", "-ac", "1", "-ar", "16000", str(wav)]
          try:
              ok, how = False, ""
              if ".m3u8" not in r.media_url.lower():
                  # route 1: fetch the first MAX_BYTES with requests, decode locally (works when the file's index is at the start)
                  import requests
                  part = Path(td) / "v.mp4"
                  with requests.get(r.media_url, headers={"User-Agent": USER_AGENT, "Range": f"bytes=0-{MAX_BYTES - 1}"}, stream=True, timeout=60) as resp:
                      rec["http_status"] = resp.status_code
                      if resp.status_code in (200, 206):
                          with open(part, "wb") as fh:
                              n = 0
                              for b in resp.iter_content(1 << 20):
                                  fh.write(b); n += len(b)
                                  if n >= MAX_BYTES: break
                  if part.exists() and part.stat().st_size > 0:
                      lc = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(SNIPPET_LEN_S), "-i", str(part),
                            "-vn", "-ac", "1", "-ar", "16000", str(wav)]
                      p = subprocess.run(lc, capture_output=True, text=True, timeout=120)
                      ok = p.returncode == 0 and wav.exists() and wav.stat().st_size > 32000; how = "partial download"
              if not ok:
                  # route 2: let ffmpeg read the stream itself (needed for HLS, or when the file's index sits at the end)
                  p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                  ok = p.returncode == 0 and wav.exists() and wav.stat().st_size > 32000; how = "ffmpeg stream"
              rec["route"] = how if ok else None
              rec["playable"] = ok
              if not ok: rec["error"] = (p.stderr or "").strip()[-150:]
              else:
                  a, sr = sf.read(wav)
                  rec["snippet_s"] = round(len(a) / sr, 1)
                  with torch.no_grad():
                      x = fe(a, sampling_rate=16000, return_tensors="pt").to(dev)
                      pr = torch.softmax(model(**x).logits[0], -1)
                  top = torch.topk(pr, 3)
                  labs = [model.config.id2label[int(j)] for j in top.indices]
                  rec.update(spoken=labs[0], spoken_p=round(float(top.values[0]), 3),
                             spoken_top3=", ".join(f"{l} {float(v):.2f}" for l, v in zip(labs, top.values)))
          except subprocess.TimeoutExpired:
              rec["playable"] = False; rec["error"] = "timeout"
          except Exception as e:
              rec["playable"] = rec.get("playable", False); rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
      rows.append(rec)
      if (i + 1) % 20 == 0: print(f"  {i+1}/{len(S)} snippets ({(time.time()-t0)/60:.1f} min)", flush=True)
      time.sleep(DELAY_S)
  A = pd.DataFrame(rows)
for c in ("spoken", "spoken_p", "spoken_top3", "error", "route", "http_status"):
    if c not in A: A[c] = None
A["playable"] = A.playable.fillna(False).astype(bool)
if not SKIP_SNIPPETS: A.to_csv(OUT / "spoken_language_sample.csv", index=False)
SP = A.groupby("service").agg(sampled=("url", "size"), playable=("playable", "sum"),
        spoken=("spoken", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().head(4).items())),
        median_confidence=("spoken_p", "median")).reset_index()
if A.playable.fillna(False).sum() == 0:
    print("no snippet could be decoded; most common errors:"); print(A.error.value_counts().head(5).to_string())
    print("HTTP status of the partial downloads:", A.http_status.value_counts(dropna=False).to_dict())
    print("example media URLs:", A.media_url.head(3).tolist())

# %% [markdown]
# ## Step 3: duration spread

# %%
bins = [0, 60, 300, 900, 1800, 1e9]; labels = ["<1 min", "1-5 min", "5-15 min", "15-30 min", ">30 min"]
M["dur_bin"] = pd.cut(M.duration_s, bins=bins, labels=labels, right=False).astype(str).replace("nan", "unknown")
D = M.pivot_table(index="service", columns="dur_bin", values="duration_s", aggfunc=lambda s: round(s.sum() / 3600, 1), fill_value=0)
Dn = M.pivot_table(index="service", columns="dur_bin", values="url", aggfunc="size", fill_value=0)
med = M.groupby("service").duration_s.median().div(60).round(1).rename("median_min")
order = [c for c in labels + ["unknown"] if c in D.columns]
D, Dn = D[order], Dn[order]
D["total_h"] = D.sum(axis=1).round(1)
D = pd.concat([D, med], axis=1)
D.to_csv(OUT / "duration_hours_by_bin.csv")
bad_media = M.media_url.notna() & ~M.media_url.fillna("").str.match(r"https?://")

# %% [markdown]
# # SEND THIS BACK

# %%
print("=== 1. text language (share of pages; 'unchecked' = under 3 words) ===")
print(T.to_string(index=False))
print("\n=== 2. spoken language on the sample (MMS-LID codes; top labels and counts) ===")
print(SP.to_string(index=False))
print("\nexamples:"); print(A.groupby("service").head(2)[["service", "year", "lid_text", "spoken_top3", "playable", "route"]].to_string(index=False))
if A.error.notna().any(): print("\nerrors seen:"); print(A.error.value_counts().head(5).to_string())
print("\n=== 3. hours by video length ===")
print(D.to_string())
print("\nvideos by length:"); print(Dn.to_string())
print(f"\npages whose media_url is not a link: {int(bad_media.sum())} (", M[bad_media].groupby('service').size().to_dict(), ")")
print("\nsaved to", OUT)
