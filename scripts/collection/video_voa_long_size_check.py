# %% [markdown]
# # How much space would the video of the long VOA programmes need? (read-only, HEAD requests only)
#
# The archive kept videos over AUDIO_ONLY_OVER_S (300 s) as audio only. This asks VOA's video server, with HEAD requests (no download),
# how big the smallest rendition of each long video is, and totals it per service, so the iSolutions request can name an exact amount.
#   SAMPLE_PER_SERVICE = 400 (default): a random sample per service, scaled up by hours; takes about 10-20 minutes.
#   SAMPLE_PER_SERVICE = None: every long video (about 20,000); about 1-2 hours. Resumable: rerun to continue.
# It also counts how many long videos are already gone (404), and gives a keyframes-only estimate as a cheaper alternative.
# Only the eight existing services are covered (the Bambara/Lingala sites are not in the manifest yet).

# %%
print("video_voa_long_size_check version 1 (20 Oct 2026, 00:15)")
# ===================== CONFIG =====================
from pathlib import Path
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
OUT = ROOT / "video_scoping" / "long_size_check"
LONG_OVER_S = 300                  # same threshold the archive used
SAMPLE_PER_SERVICE = 400           # None = check every long video
N_WORKERS = 8
SUFFIXES = ["_240p.mp4", "_mobile.mp4", "_270p.mp4", "_360p.mp4"]   # smallest-looking renditions; the smallest that exists is used
KEYFRAME_EVERY_S = 5               # keyframes-only alternative: one frame every N seconds
KEYFRAME_KB = 12                   # typical size of one small JPEG frame
USER_AGENT = "ALBA research archive (University of Southampton; public-domain VOA material)"
# ===================================================
import re, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, requests
pd.set_option("display.width", 250)
OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / "head_results.csv"
_tl = threading.local()
def http():
    if not hasattr(_tl, "s"): _tl.s = requests.Session(); _tl.s.headers["User-Agent"] = USER_AGENT
    return _tl.s
RENDITION_RE = r"(.*?)(?:_(?:hq|fullhd|1080p|720p|480p|360p|270p|240p|mobile|sd|low))?(\.mp4)(\?.*)?$"

def head(u):
    try:
        r = http().head(u, timeout=20, allow_redirects=True)
        return r.status_code, int(r.headers.get("Content-Length", 0) or 0)
    except Exception as e:
        return type(e).__name__, 0

def check(row):
    """HEAD the small renditions and the crawled file; keep the smallest that answers 200"""
    u = row["media_url"]; m = re.match(RENDITION_RE, u, re.I)
    cands = [m.group(1) + s for s in SUFFIXES] if m else []
    found, statuses = [], []
    for c in dict.fromkeys(cands + [u]):
        st, n = head(c); statuses.append(st)
        if st == 200 and n > 0: found.append((n, c))
    best = min(found) if found else (0, None)
    gone = not found and any(s in (403, 404, 410) for s in statuses)
    return dict(video_id=row["video_id"], bytes=best[0], url=best[1], gone=gone, status=";".join(map(str, sorted(set(statuses), key=str))))

# %% [markdown]
# ## Check the long videos

# %%
M = pd.read_parquet(MANIFEST)
L = M[M.keep & ~M.is_hls & (M.duration_s > LONG_OVER_S) & M.media_url.fillna("").str.match(r"https?://")].copy()
print(f"{len(L):,} kept long videos (> {LONG_OVER_S} s), {L.duration_s.sum()/3600:,.0f} h, by service:")
print(L.groupby("service").agg(videos=("video_id", "size"), hours=("duration_s", lambda s: round(s.sum() / 3600))).to_string())
T = L if SAMPLE_PER_SERVICE is None else L.loc[L.sample(frac=1, random_state=0).groupby("service").head(SAMPLE_PER_SERVICE).index]   # no groupby-apply (drops the service column)
done = pd.read_csv(RES) if RES.exists() else pd.DataFrame(columns=["video_id"])
todo = T[~T.video_id.isin(set(done.video_id))]
print(f"\nchecking {len(todo):,} videos ({len(done):,} already done)")
buf, t0 = [], time.time()
with ThreadPoolExecutor(N_WORKERS) as ex:
    futs = [ex.submit(check, r) for r in todo[["video_id", "media_url"]].to_dict("records")]
    for i, f in enumerate(as_completed(futs), 1):
        buf.append(f.result())
        if len(buf) >= 200 or i == len(futs):
            pd.DataFrame(buf).to_csv(RES, mode="a", header=not RES.exists(), index=False); buf = []
        if i % 1000 == 0: print(f"  {i:,}/{len(futs):,} ({(time.time()-t0)/60:.0f} min)", flush=True)

# %% [markdown]
# # SEND THIS BACK

# %%
H = pd.read_csv(RES).drop_duplicates("video_id", keep="last").merge(L[["video_id", "service", "duration_s"]], on="video_id")
H["ok"] = H.bytes > 0
H["suffix"] = H.url.fillna("").str.extract(r"(_\w+)?\.mp4", expand=False).fillna("(crawled)")
rows = []
for sv, g in L.groupby("service"):
    h = H[H.service == sv]; ok = h[h.ok]
    gb_per_h = ok.bytes.sum() / 1e9 / max(ok.duration_s.sum() / 3600, 1e-9) if len(ok) else np.nan
    share_online = h.ok.mean() if len(h) else np.nan
    hours = g.duration_s.sum() / 3600
    rows.append(dict(service=sv, long_videos=len(g), hours=round(hours), checked=len(h), online=int(h.ok.sum()), gone=int(h.gone.sum()),
                     GB_per_hour=round(gb_per_h, 2), est_GB_online=round(gb_per_h * hours * share_online) if len(ok) else None,
                     keyframes_GB=round(hours * 3600 / KEYFRAME_EVERY_S * KEYFRAME_KB / 1e6, 1)))
R = pd.DataFrame(rows); R.loc["total"] = R.sum(numeric_only=True); R.loc["total", "service"] = "total"
R.loc["total", "GB_per_hour"] = round(R.loc["total", "est_GB_online"] / max(R.loc["total", "hours"] * (H.ok.mean()), 1e-9), 2)
R.to_csv(OUT / "summary.csv", index=False)
mode = "every long video" if SAMPLE_PER_SERVICE is None else f"sample of up to {SAMPLE_PER_SERVICE} per service, scaled by hours"
print(f"=== video for the long programmes ({mode}) ===")
print(R.to_string(index=False))
tb = R.loc["total", "est_GB_online"] / 1000
print(f"\nsmallest-rendition video of all long programmes still online: about {tb:.2f} TB"
      f" (plus 15% margin: {tb*1.15:.2f} TB)")
print(f"keyframes only (1 frame / {KEYFRAME_EVERY_S} s): about {R.loc['total', 'keyframes_GB']:,.0f} GB")
print(f"already gone among checked long videos: {int(H.gone.sum()):,} of {len(H):,} ({H.gone.mean():.1%})")
print("rendition used:", H[H.ok].suffix.value_counts().to_dict())
print("statuses seen:", H.status.value_counts().head(6).to_dict())
print("saved to", OUT)
