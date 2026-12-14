# %% [markdown]
# # ALBA: look for the missing VOA files in the Internet Archive (Wayback Machine), and recover the ones it holds
#
# The 2,286 kept items that VOA no longer serves (almost all on its legacy store av.voanews.com/Videoroot/Archive) may have been
# captured by the Internet Archive. For each one this asks the Wayback CDX index whether a capture of the file exists, also under any
# other rendition of the same file name (e.g. _hq, _mobile), and keeps only captures that were served as video with HTTP 200.
#   Step 1 (CHECK, ~40-60 min, resumable): one polite query per item; nothing downloaded.
#   Step 2 (RECOVER, off by default): downloads each capture found (the raw file, via the "id_" form of the Wayback URL), checks it is a
#          real video with ffprobe, saves it in the archive folder under the item's own ID, and records it in archive_index.csv with the
#          Wayback URL as rendition_url, so the manifest can label it "recovered_wayback" (video_voa_archive v1.6).
#          Long items (> 300 s) get the same treatment as the main archive: Opus audio + the video kept.
# Run Step 1 first, send the summary, then decide whether to switch RUN_RECOVER on.

# %%
print("alba_wayback_recovery version 1 (26 Oct 2026, 20:10)")
# ===================== CONFIG =====================
from pathlib import Path
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
ARCHIVE = ROOT / "video_archive" / "voa"
OUT = ROOT / "alba" / "results" / "wayback"
RUN_CHECK = True
RUN_RECOVER = False          # switch on after looking at the Step 1 summary
DELAY_S = 1.5                # between requests to archive.org (be polite; it throttles heavy users)
LONG_OVER_S = 300
USER_AGENT = "ALBA research archive (University of Southampton; recovering public-domain VOA material)"
# ===================================================
import re, time, json, hashlib, subprocess, datetime as dt
import numpy as np, pandas as pd, requests
pd.set_option("display.width", 250)
OUT.mkdir(parents=True, exist_ok=True)
CHECKS = OUT / "wayback_check.csv"
S = requests.Session(); S.headers["User-Agent"] = USER_AGENT
_last = [0.0]
def get(url, **kw):
    wait = DELAY_S - (time.time() - _last[0])
    if wait > 0: time.sleep(wait)
    _last[0] = time.time()
    for attempt in range(3):
        try:
            r = S.get(url, timeout=60, **kw)
            if r.status_code in (429, 503):                       # throttled: back off and retry
                time.sleep(30 * (attempt + 1)); continue
            return r
        except Exception as e:
            err = e; time.sleep(10)
    return None
def now(): return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")

M = pd.read_parquet(MANIFEST)
G = M[M.keep & M.availability.isin(["gone_from_source", "failed_other"])].copy()
G["host"] = G.media_url.str.extract(r"https?://([^/]+)")[0]
print(f"{len(G):,} kept items not archived; by host:", G.host.value_counts().to_dict())

RENDITION_RE = r"^(.*?)(?:_(?:hq|fullhd|1080p|720p|480p|360p|270p|240p|mobile|sd|low))?\.(mp4|flv|m4v|mov)(\?.*)?$"
def stem(u):
    m = re.match(RENDITION_RE, re.sub(r"^https?://", "", u), re.I)
    return m.group(1) if m else re.sub(r"^https?://", "", u).split("?")[0]

def cdx(u, prefix=False):
    q = {"url": (stem(u) + "*") if prefix else u, "output": "json", "fl": "timestamp,original,mimetype,statuscode,length",
         "filter": "statuscode:200", "collapse": "digest", "limit": "50"}
    r = get("https://web.archive.org/cdx/search/cdx", params=q)
    if r is None: return None
    if r.status_code != 200: return f"cdx http {r.status_code}"
    try: rows = r.json()
    except Exception: return []
    return [dict(zip(rows[0], x)) for x in rows[1:]] if rows else []

# %% [markdown]
# ## Step 1: is each missing file in the Wayback Machine?

# %%
if RUN_CHECK:
    done = pd.read_csv(CHECKS) if CHECKS.exists() else pd.DataFrame(columns=["video_id"])
    todo = G[~G.video_id.isin(set(done.video_id))]
    print(f"checking {len(todo):,} items ({len(done):,} already done); about {len(todo) * DELAY_S * 1.3 / 60:.0f} min")
    buf, t0 = [], time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        rec = dict(video_id=r.video_id, service=r.service, media_url=r.media_url, found=False, n_captures=0, capture_url=None,
                   capture_original=None, mimetype=None, length=None, how=None, error=None, checked_at=now())
        caps = cdx(r.media_url)                                        # the exact file
        how = "exact"
        if isinstance(caps, list) and not any(c["mimetype"].startswith("video") for c in caps):
            caps = cdx(r.media_url, prefix=True); how = "other_rendition"   # any rendition of the same file name
        if caps is None or isinstance(caps, str): rec["error"] = caps or "no answer"
        else:
            vids = [c for c in caps if c["mimetype"].startswith("video") or c["original"].lower().split("?")[0].endswith(".mp4")]
            if vids:
                best = sorted(vids, key=lambda c: int(c["length"]) if str(c["length"]).isdigit() else 1e12)[0]   # smallest capture
                rec.update(found=True, n_captures=len(vids), capture_original=best["original"], mimetype=best["mimetype"],
                           length=best["length"], how=how,
                           capture_url=f"https://web.archive.org/web/{best['timestamp']}id_/{best['original']}")
        buf.append(rec)
        if len(buf) >= 25 or i == len(todo):
            pd.DataFrame(buf).to_csv(CHECKS, mode="a", header=not CHECKS.exists(), index=False); buf = []
        if i % 200 == 0: print(f"  {i:,}/{len(todo):,} ({(time.time() - t0) / 60:.0f} min)", flush=True)

# %% [markdown]
# ## Step 2: recover the files found (off by default)

# %%
INDEX = ARCHIVE / "archive_index.csv"
COLS = ["video_id", "file", "kind", "status", "bytes", "sha1", "rendition_url", "thumb_file", "error", "checked_at"]
LVINDEX = ARCHIVE / "long_video_index.csv"
LV_COLS = ["video_id", "video_file", "status", "video_bytes", "video_sha1", "video_rendition_url", "error", "checked_at"]
def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def probe(f):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(f)],
                       capture_output=True, text=True, timeout=120)
    try: j = json.loads(p.stdout)
    except Exception: return None, False, False
    kinds = {s.get("codec_type") for s in j.get("streams", [])}
    return float(j.get("format", {}).get("duration") or 0), "video" in kinds, "audio" in kinds
def write(path, cols, rec): pd.DataFrame([rec]).reindex(columns=cols).to_csv(path, mode="a", header=not path.exists(), index=False)

if RUN_RECOVER:
    C = pd.read_csv(CHECKS).drop_duplicates("video_id", keep="last")
    C = C[C.found.astype(str).str.lower() == "true"].merge(M[["video_id", "duration_s"]], on="video_id")
    have = set(pd.read_csv(INDEX, usecols=["video_id", "status"]).query("status == 'ok'").video_id) if INDEX.exists() else set()
    C = C[~C.video_id.isin(have)]
    print(f"recovering {len(C):,} files from the Wayback Machine")
    got = bad = 0
    for r in C.itertuples():
        out_dir = ARCHIVE / r.service.replace("+", "_"); out_dir.mkdir(exist_ok=True)
        f = out_dir / f"{r.video_id}.mp4"; tmp = f.with_suffix(".part")
        resp = get(r.capture_url, stream=True)
        if resp is None or resp.status_code != 200: bad += 1; continue
        with open(tmp, "wb") as fh:
            for b in resp.iter_content(1 << 20): fh.write(b)
        dur, has_v, has_a = probe(tmp)
        if not dur or not has_v or tmp.stat().st_size < 10_000:
            tmp.unlink(missing_ok=True); bad += 1; print(f"  {r.video_id}: capture is not a playable video, skipped"); continue
        tmp.replace(f); n, sha = f.stat().st_size, sha1_file(f)
        rec = dict(video_id=r.video_id, file=str(f.relative_to(ARCHIVE)), kind="video", status="ok", bytes=n, sha1=sha,
                   rendition_url=r.capture_url, checked_at=now())
        if (r.duration_s or dur) > LONG_OVER_S:
            if has_a:
                fa = f.with_suffix(".opus")
                p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(f), "-vn", "-ac", "1", "-ar", "16000",
                                    "-c:a", "libopus", "-b:a", "32k", str(fa)], capture_output=True, text=True, timeout=1800)
                if p.returncode == 0 and fa.exists():
                    write(LVINDEX, LV_COLS, dict(video_id=r.video_id, video_file=rec["file"], status="ok", video_bytes=n, video_sha1=sha,
                                                 video_rendition_url=r.capture_url, checked_at=now()))
                    rec.update(file=str(fa.relative_to(ARCHIVE)), bytes=fa.stat().st_size, sha1=sha1_file(fa), kind="audio_only")
            else: rec["kind"] = "video_no_audio"
        elif not has_a: rec["kind"] = "video_no_audio"
        write(INDEX, COLS, rec); got += 1
        if got % 100 == 0: print(f"  {got:,} recovered", flush=True)
    print(f"recovered {got:,}; failed or unplayable {bad:,}. Rerun video_voa_archive v1.6 to rebuild the manifest.")

# %% [markdown]
# # SEND THIS BACK

# %%
if CHECKS.exists():
    C = pd.read_csv(CHECKS).drop_duplicates("video_id", keep="last").merge(G[["video_id", "host", "duration_s"]], on="video_id", how="left")
    C["found"] = C.found.astype(str).str.lower() == "true"
    C["year"] = C.video_id.map(M.set_index("video_id").published.dt.year)
    print(f"checked {len(C):,} of {len(G):,}; found in the Wayback Machine: {int(C.found.sum()):,} ({100 * C.found.mean():.1f}%), "
          f"{C[C.found].duration_s.sum() / 3600:.1f} h; errors {int(C.error.notna().sum())}")
    print("\nby service:"); print(C.groupby("service").agg(missing=("video_id", "size"), found=("found", "sum")).assign(
        pct=lambda d: (100 * d.found / d.missing).round(1)).to_string())
    print("\nby host:", C.groupby("host").found.agg(["size", "sum"]).to_dict("index"))
    print("by year:", C.groupby("year").found.agg(["size", "sum"]).to_dict("index"))
    print("how found:", C[C.found].how.value_counts().to_dict(), "| mimetypes:", C[C.found].mimetype.value_counts().head(4).to_dict())
    sz = pd.to_numeric(C[C.found].length, errors="coerce")
    print(f"size of the captures: {sz.sum() / 1e9:.1f} GB (median {sz.median() / 1e6:.1f} MB)")
    if C.error.notna().any(): print("errors:", C.error.value_counts().head(4).to_dict())
    print("examples:"); print(C[C.found][["video_id", "capture_original"]].head(3).to_string(index=False))
print("saved to", OUT)
