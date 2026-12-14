# %% [markdown]
# # VOA video: release manifest + safety archive of the files themselves
#
# VOA's own video is US public domain, so we are allowed to keep (and later share) copies.
#   Step 1 (seconds, no network): builds release/video_manifest.parquet from the crawl.
#   Step 2 (resumable): downloads every kept item not yet archived, which also RETRIES every item that failed before (e.g. the HTTP 404s),
#          and stamps each attempt with a date (checked_at), so the manifest can say when an item was last found missing.
#   Step 3 (new in v1.3, resumable): downloads the VIDEO of the long programmes (> AUDIO_ONLY_OVER_S) that earlier runs kept as audio
#          only, oldest first, at the smallest rendition VOA serves (checked per item with HEAD requests). The Opus audio is kept too.
#          Also repairs long items whose audio extraction failed (video kept, audio missing).
#   Step 4: rewrites the manifest with the archive details (path, bytes, SHA-1 for audio and video, availability, last check), SEND THIS BACK.
#
# v1.7 (27 Oct 2026): HTTP 403 now also counts as gone_from_source. VOA's legacy store (av.voanews.com, Dell EMC ViPR object storage)
# began answering 403 instead of 404 for some missing files around 26 Oct 2026; checked: those files return 404 to a direct request,
# while files that exist still return 200, so this is not a block on our requests.
# v1.6 (26 Oct 2026): items recovered from the Internet Archive by alba_wayback_recovery (rendition_url on web.archive.org) are labelled
# availability "recovered_wayback" instead of "archived"; nothing else changes.
# v1.5 (25 Oct 2026): videos with no audio track (silent clips, e.g. alba_010132, 029453, 037993) are detected with ffprobe and
# recorded as kind "video_no_audio" instead of failing audio extraction on every run.
# v1.4 (22 Oct 2026): video IDs are now FIXED. They are kept in release/video_id_map.csv (seeded from the existing release manifest, so
# every current alba_ number stays the same); pages new to the crawl (VOA Bambara and Lingala, via video_voa_manifest v1.3) get new
# numbers after the highest one. Before any download the script checks that archived files sit in the folder of the service their ID
# belongs to, and stops if not. Use v1.4 from now on; v1.3 must not be run once the crawl contains new services.
# v1.3 changes from v1.2: KEEP_LONG_VIDEO (long items now keep both .mp4 and .opus); Step 3; checked_at in the index; availability and
# video_* columns in the manifest; the retry is reported separately. Old index rows (v1, v1.2) are still read.
#
# To stop Step 2 or 3 cleanly (Jupyter's stop button does not stop download threads): create a file called STOP in the archive folder,
#   (ARCHIVE / "STOP").touch()   in another cell; or restart the kernel. Rerunning resumes where it stopped.

# %%
print("video_voa_archive version 1.7 (27 Oct 2026, 00:55)")
# ===================== CONFIG =====================
from pathlib import Path
ROOT = Path("./alba_data")  # set to your ALBA data folder
CRAWL = ROOT / "video_scoping" / "voa_manifest" / "voa_video_manifest.parquet"         # has page text
CHECKED = ROOT / "video_scoping" / "voa_check" / "voa_manifest_with_text_lid.parquet"   # text_clean + language IDs (video_voa_check)
SPOKEN = ROOT / "video_scoping" / "voa_check" / "spoken_language_sample.csv"
RELEASE = ROOT / "release"
ARCHIVE = ROOT / "video_archive" / "voa"
RUN_ARCHIVE = True          # Step 2: new items + retry of failed ones
RUN_LONG_VIDEO = True       # Step 3: video of the long programmes
PREFER_SMALLEST = True      # Step 2: use the smallest rendition VOA serves (checked on a sample first)
N_WORKERS = 8               # parallel downloads (VOA video is served from a CDN)
RESERVE_GB = 200            # stop when free disk space falls below this
MAX_HOURS_PER_RUN = None    # e.g. 6 to stop after six hours; rerun to continue
GET_THUMBNAILS = True
AUDIO_ONLY_OVER_S = 300     # videos longer than this get a mono 16 kHz Opus audio file
KEEP_LONG_VIDEO = True      # v1.3: keep the video of long items too (False = v1.2 behaviour: delete it, keep audio only)
LONG_ORDER = "oldest"       # Step 3 order: "oldest" first (most at risk), or "shortest" first (most items per GB)
LONG_SUFFIXES = ["_240p.mp4", "_mobile.mp4", "_270p.mp4", "_360p.mp4"]   # Step 3 candidates; the smallest that answers is used
USER_AGENT = "ALBA research archive (University of Southampton; public-domain VOA material)"
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import re, os, time, json, shutil, hashlib, threading, collections, itertools, subprocess, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, requests
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
RELEASE.mkdir(parents=True, exist_ok=True); ARCHIVE.mkdir(parents=True, exist_ok=True)
SERVICE_LANGS = {"amh": "amh", "hau": "hau", "kin+run": "kin|run", "orm": "orm", "sna+nde": "sna|nde|eng", "som": "som", "swa": "swa", "tir": "tir",
                 "bam": "bam", "lin": "lin"}
SITES = {"swa": "www.voaswahili.com", "hau": "www.voahausa.com", "amh": "amharic.voanews.com", "orm": "www.voaafaanoromoo.com",
         "tir": "tigrigna.voanews.com", "som": "www.voasomali.com", "kin+run": "www.radiyoyacuvoa.com", "sna+nde": "www.voazimbabwe.com",
         "bam": "www.voabambara.com", "lin": "www.voalingala.com"}
IDMAP = RELEASE / "video_id_map.csv"                                                     # v1.4: url -> fixed video_id
INDEX = ARCHIVE / "archive_index.csv"
COLS = ["video_id", "file", "kind", "status", "bytes", "sha1", "rendition_url", "thumb_file", "error", "checked_at"]
V12_COLS = COLS[:9]                                                                      # v1.2 rows had no "checked_at"
V1_COLS = ["video_id", "file", "status", "bytes", "sha1", "rendition_url", "thumb_file", "error"]   # v1 rows had no "kind"
LVINDEX = ARCHIVE / "long_video_index.csv"                                               # Step 3: the video files of long items
LV_COLS = ["video_id", "video_file", "status", "video_bytes", "video_sha1", "video_rendition_url", "error", "checked_at"]
def now(): return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")

def _read_csv_rows(path, layouts):
    import csv
    rows, bad = [], 0
    if not path.exists(): return rows, bad
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for i, r in enumerate(csv.reader(fh)):
            if i == 0 or r[:1] == ["video_id"]: continue
            for cols, extra in layouts:
                if len(r) == len(cols): d = dict(zip(cols, r)); d.update(extra); rows.append(d); break
            else: bad += 1
    return rows, bad
def read_index(repair=False):
    """reads the archive index whatever version wrote each row; skips a half-written last line after a crash"""
    rows, bad = _read_csv_rows(INDEX, [(COLS, {}), (V12_COLS, {}), (V1_COLS, {"kind": "video"})])
    I = pd.DataFrame(rows, columns=COLS).replace("", np.nan)
    I["bytes"] = pd.to_numeric(I["bytes"], errors="coerce").fillna(0)
    if repair and INDEX.exists():
        I.to_csv(INDEX, index=False)
        if bad: print(f"archive index repaired: {bad} unreadable line(s) dropped (those videos will simply be fetched again)")
    return I
def read_lv(repair=False):
    rows, bad = _read_csv_rows(LVINDEX, [(LV_COLS, {})])
    L = pd.DataFrame(rows, columns=LV_COLS).replace("", np.nan)
    L["video_bytes"] = pd.to_numeric(L["video_bytes"], errors="coerce").fillna(0)
    if repair and LVINDEX.exists():
        L.to_csv(LVINDEX, index=False)
        if bad: print(f"long-video index repaired: {bad} unreadable line(s) dropped")
    return L
_tl = threading.local()
def http():
    if not hasattr(_tl, "s"): _tl.s = requests.Session(); _tl.s.headers["User-Agent"] = USER_AGENT
    return _tl.s
def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
NO_AUDIO = "no audio track"
def has_audio(f):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(f)],
                       capture_output=True, text=True, timeout=120)
    return "audio" in p.stdout
def extract_audio(f):
    """mono 16 kHz Opus from a LOCAL video file (ffmpeg never touches HTTPS); returns (path or None, error)"""
    if not has_audio(f): return None, NO_AUDIO
    fa = f.with_suffix(".opus")
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(f), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "libopus", "-b:a", "32k", str(fa)], capture_output=True, text=True, timeout=1800)
    if p.returncode == 0 and fa.exists() and fa.stat().st_size > 1000: return fa, None
    return None, "audio extraction failed: " + " ".join((p.stderr or "").split())[-80:]

# %% [markdown]
# ## Step 1: release manifest (no network)

# %%
def fixed_ids(M):
    """video_id per row of M (already in service/date/url order). Existing IDs never change; new urls are numbered after the highest."""
    if IDMAP.exists():
        mp = pd.read_csv(IDMAP)
    elif (RELEASE / "video_manifest.parquet").exists():          # first v1.4 run: take the numbering the files on disk were saved under
        mp = pd.read_parquet(RELEASE / "video_manifest.parquet", columns=["url", "video_id"])
        print(f"video ID map created from the existing release manifest ({len(mp):,} IDs)")
    else:
        mp = pd.DataFrame(columns=["url", "video_id"])
    assert mp.url.is_unique and mp.video_id.is_unique, "video_id_map has duplicates: stop and send this back"
    known = dict(zip(mp.url, mp.video_id))
    nxt = max([int(v.rsplit("_", 1)[1]) for v in mp.video_id] or [-1]) + 1
    new = [u for u in M.url if u not in known]
    for i, u in enumerate(new): known[u] = f"alba_{nxt + i:06d}"
    global PENDING_MAP                                    # written only after the ID check passes (see build_manifest)
    PENDING_MAP = pd.DataFrame({"url": list(known), "video_id": list(known.values())}) if (new or not IDMAP.exists()) else None
    if new: print(f"{len(new):,} new pages numbered alba_{nxt:06d} to alba_{nxt + len(new) - 1:06d}")
    gone = set(mp.url) - set(M.url)
    if gone: print(f"note: {len(gone):,} mapped pages are no longer in the crawl (their IDs stay reserved)")
    return [known[u] for u in M.url]

def check_ids_match_files(M):
    """every archived file must sit in the folder of the service its ID belongs to; otherwise IDs have shifted"""
    I = read_index(); I = I[I.status == "ok"].drop_duplicates("video_id", keep="last")
    if not len(I): return
    folder = I.file.str.split("/").str[0]
    want = I.video_id.map(M.set_index("video_id").service.str.replace("+", "_", regex=False))
    bad = I[folder != want]
    if len(bad):
        print(bad.assign(expected=want[bad.index]).head(10)[["video_id", "file", "expected"]].to_string(index=False))
        raise RuntimeError(f"{len(bad):,} archived files do not match their video IDs: STOP, do not download, send this output back")
    print(f"ID check passed: all {len(I):,} archived files match their IDs")

def build_manifest():
    C = pd.read_parquet(CRAWL)
    K = pd.read_parquet(CHECKED)
    keep_cols = [c for c in ["url", "text_clean", "text_clean_words", "lid_title", "lid_description", "lid_text_clean", "date"] if c in K]
    M = C.drop(columns=[c for c in keep_cols if c != "url" and c in C]).merge(K[keep_cols], on="url", how="left")
    for c in ("title", "description"):                        # same fallback as video_voa_check v1.2
        if f"sm_{c}" in M: M[c] = M[c].where(M[c].fillna("").str.strip() != "", M[f"sm_{c}"])
    pub = M["published"].fillna(M["sm_published"]) if "sm_published" in M else M["published"]
    M["published"] = pd.to_datetime(pub, errors="coerce", utc=True)
    M = M.sort_values(["service", "published", "url"], na_position="last").reset_index(drop=True)
    M["video_id"] = fixed_ids(M)
    M["voa_item_id"] = M.url.str.extract(r"/(\d{4,})\.html", expand=False)
    M["site"] = M.service.map(SITES); M["service_languages"] = M.service.map(SERVICE_LANGS)
    M["agency_credit"] = M.agency_credit.fillna(False).astype(bool)
    M["media_is_link"] = M.media_url.fillna("").str.match(r"https?://")
    M["is_hls"] = M.media_url.fillna("").str.contains(r"\.m3u8", case=False)
    first = M[M.media_is_link].drop_duplicates("media_url")
    M["duplicate_of"] = None
    dup = M.media_is_link & M.media_url.duplicated(keep="first")
    M.loc[dup, "duplicate_of"] = M.loc[dup, "media_url"].map(first.set_index("media_url").video_id)
    M["exclude_reason"] = np.select([M.agency_credit, ~M.media_is_link, M.duplicate_of.notna()],
                                    ["agency_credit", "no_media_link", "duplicate_media"], default="")
    M["keep"] = M.exclude_reason == ""
    bins = [0, 60, 300, 900, 1800, 1e9]; labels = ["<1 min", "1-5 min", "5-15 min", "15-30 min", ">30 min"]
    M["length_bin"] = pd.cut(M.duration_s, bins=bins, labels=labels, right=False).astype(str).replace("nan", "unknown")
    if SPOKEN.exists():
        S = pd.read_csv(SPOKEN)[["url", "spoken", "spoken_p"]].rename(columns={"spoken": "spoken_lang_sample", "spoken_p": "spoken_p_sample"})
        M = M.merge(S.drop_duplicates("url"), on="url", how="left")
    else:
        M["spoken_lang_sample"] = None; M["spoken_p_sample"] = np.nan
    for c in ("title", "description", "text", "text_clean"):   # text is public domain VOA material, but not on agency-credited pages
        if c in M: M.loc[M.agency_credit, c] = None
    if INDEX.exists():
        I = read_index().drop_duplicates("video_id", keep="last")
        I["availability"] = np.where(I.status == "ok", "archived",
                                     np.where(I.error.fillna("").str.match(r"http (403|404|410)"), "gone_from_source", "failed_other"))
        I.loc[(I.status == "ok") & I.rendition_url.fillna("").str.contains("web.archive.org"), "availability"] = "recovered_wayback"
        I = I.rename(columns={"checked_at": "last_checked"})
        A = I[I.status == "ok"][["video_id", "kind", "file", "bytes", "sha1", "rendition_url", "thumb_file"]]
        M = M.merge(A, on="video_id", how="left").merge(I[["video_id", "availability", "last_checked"]], on="video_id", how="left")
        M.loc[M.keep & M.availability.isna(), "availability"] = "not_attempted"
    if LVINDEX.exists():
        L = read_lv().drop_duplicates("video_id", keep="last")
        L = L[L.status == "ok"][["video_id", "video_file", "video_bytes", "video_sha1", "video_rendition_url"]]
        M = M.merge(L, on="video_id", how="left")
        has_v = M.video_file.notna() if "video_file" in M else False
        if "kind" in M: M.loc[has_v & (M.kind == "audio_only"), "kind"] = "audio+video"
    cols = ["video_id", "service", "site", "service_languages", "url", "voa_item_id", "published", "title", "description", "text", "text_clean",
            "text_words", "text_clean_words", "lid_title", "lid_description", "lid_text_clean", "spoken_lang_sample", "spoken_p_sample",
            "duration_s", "length_bin", "media_url", "is_hls", "thumbnail", "agency_credit", "duplicate_of", "exclude_reason", "keep",
            "availability", "last_checked", "kind", "file", "bytes", "sha1", "rendition_url",
            "video_file", "video_bytes", "video_sha1", "video_rendition_url", "thumb_file"]
    M = M[[c for c in cols if c in M]]
    check_ids_match_files(M)                               # raises before anything is written if IDs and files disagree
    if PENDING_MAP is not None: PENDING_MAP.to_csv(IDMAP, index=False)
    M.to_parquet(RELEASE / "video_manifest.parquet", index=False)
    return M

read_index(repair=True); read_lv(repair=True)
PENDING_MAP = None
M = build_manifest()
print(f"{len(M):,} video pages; kept {int(M.keep.sum()):,} ({M[M.keep].duration_s.sum()/3600:,.0f} h); excluded:",
      M.exclude_reason[M.exclude_reason != ""].value_counts().to_dict())

# %% [markdown]
# ## Shared download runner

# %%
def free_gb(): return shutil.disk_usage(ARCHIVE).free / 1e9
def run_pool(rows, fn, write, label):
    """runs fn over rows in parallel; fn returns a list of (kind, record); write(kind, records) appends them; stops on STOP/disk/time"""
    (ARCHIVE / "STOP").unlink(missing_ok=True)
    t0, got, gb, buf, stop_reason = time.time(), 0, 0.0, collections.defaultdict(list), None
    def flush():
        for k in list(buf):
            if buf[k]: write(k, buf[k]); buf[k] = []
    it = iter(rows)
    with ThreadPoolExecutor(N_WORKERS) as ex:
        running = {ex.submit(fn, r) for r in itertools.islice(it, N_WORKERS * 2)}
        while running:
            fin = next(as_completed(running)); running.remove(fin)
            try: out = fin.result() or []
            except Exception as e: out = []; print("  worker error:", type(e).__name__, str(e)[:100])
            for k, rec in out:
                buf[k].append(rec)
                if rec.get("status") == "ok": got += 1; gb += float(rec.get("bytes", rec.get("video_bytes", 0)) or 0) / 1e9
            if sum(map(len, buf.values())) >= 25: flush()
            if (ARCHIVE / "STOP").exists(): stop_reason = stop_reason or "STOP file"
            elif free_gb() < RESERVE_GB: stop_reason = "disk reserve reached"; (ARCHIVE / "STOP").touch()
            elif MAX_HOURS_PER_RUN and time.time() - t0 > MAX_HOURS_PER_RUN * 3600: stop_reason = "time limit"; (ARCHIVE / "STOP").touch()
            if not stop_reason:
                nxt = next(it, None)
                if nxt is not None: running.add(ex.submit(fn, nxt))
            if got and got % 200 == 0 and out and out[0][1].get("status") == "ok":
                el = time.time() - t0
                print(f"  {label}: {got:,} files, {gb:,.1f} GB, {gb / el * 3600:,.0f} GB/hour, {el/3600:.1f} h elapsed; free {free_gb():,.0f} GB", flush=True)
    flush(); (ARCHIVE / "STOP").unlink(missing_ok=True)
    print(f"{label} stopped: {stop_reason or 'all done'}; this run saved {got:,} files, {gb:,.1f} GB in {(time.time()-t0)/3600:.2f} h")

def write_rows(kind, recs):
    path, cols = (INDEX, COLS) if kind == "main" else (LVINDEX, LV_COLS)
    pd.DataFrame(recs).reindex(columns=cols).to_csv(path, mode="a", header=not path.exists(), index=False)

# %% [markdown]
# ## Step 2: archive new items and retry failed ones (resumable; create ARCHIVE/STOP to stop)

# %%
RENDITION_RE = r"(.*?)(?:_(?:hq|fullhd|1080p|720p|480p|360p|270p|240p|mobile|sd|low))?(\.mp4)(\?.*)?$"
def smaller_candidates(u):
    """(suffix, url) for other renditions VOA's video server commonly offers for the same file, smallest first"""
    m = re.match(RENDITION_RE, u, re.I)
    if not m: return []
    sufs = ["_240p.mp4", "_270p.mp4", "_mobile.mp4", "_360p.mp4", "_sd.mp4", "_480p.mp4", ".mp4"]
    return [(x, m.group(1) + x) for x in sufs]

def head_size(u):
    try:
        r = http().head(u, timeout=20, allow_redirects=True)
        return int(r.headers.get("Content-Length", 0)) if r.status_code == 200 else 0
    except Exception: return 0

def learn_rendition(sample_urls):
    """which suffix gives a smaller working file than the crawled one, on a sample"""
    wins = collections.Counter(); tried = 0
    for u in sample_urls:
        base = head_size(u)
        if not base: continue
        tried += 1
        for suf, c in smaller_candidates(u):
            if c == u: continue
            s = head_size(c)
            if s and s < 0.8 * base:
                wins[suf] += 1; break
        time.sleep(0.2)
    return wins, tried

def fetch(urls, f):
    """tries each url in turn; saves the first that works to f; returns (n_bytes, sha1, url, error)"""
    err = None
    for u in dict.fromkeys(urls):
        try:
            h = hashlib.sha1(); n = 0; tmp = f.with_suffix(".part")
            with http().get(u, stream=True, timeout=60) as r:
                if r.status_code != 200: err = f"http {r.status_code}"; continue
                with open(tmp, "wb") as fh:
                    for b in r.iter_content(1 << 20):
                        if (ARCHIVE / "STOP").exists(): fh.close(); tmp.unlink(missing_ok=True); return None
                        fh.write(b); h.update(b); n += len(b)
            if n < 10_000: tmp.unlink(missing_ok=True); err = "too small"; continue
            tmp.replace(f); return n, h.hexdigest(), u, None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:100]}"
    return 0, None, None, err

def download(row, rendition_suffix):
    if (ARCHIVE / "STOP").exists(): return None
    out_dir = ARCHIVE / row["service"].replace("+", "_"); out_dir.mkdir(exist_ok=True)
    f = out_dir / f"{row['video_id']}.mp4"
    rec = dict(video_id=row["video_id"], file=str(f.relative_to(ARCHIVE)), kind="video", status="", bytes=0, sha1=None, rendition_url=None,
               thumb_file=None, error=None, checked_at=now())
    urls = []
    if rendition_suffix:
        m = re.match(RENDITION_RE, row["media_url"], re.I)
        if m: urls.append(m.group(1) + rendition_suffix)
    urls.append(row["media_url"])
    got = fetch(urls, f)
    if got is None: return None
    n, sha, u, err = got
    out = []
    if n:
        rec.update(status="ok", bytes=n, sha1=sha, rendition_url=u)
        if AUDIO_ONLY_OVER_S and (row.get("duration_s") or 0) > AUDIO_ONLY_OVER_S:
            fa, aerr = extract_audio(f)
            if fa:
                if KEEP_LONG_VIDEO:   # the video goes to the long-video index, the audio becomes the main record
                    out.append(("lv", dict(video_id=row["video_id"], video_file=rec["file"], status="ok", video_bytes=n, video_sha1=sha,
                                           video_rendition_url=u, checked_at=rec["checked_at"])))
                else: f.unlink()
                rec.update(file=str(fa.relative_to(ARCHIVE)), bytes=fa.stat().st_size, sha1=sha1_file(fa), kind="audio_only")
            elif aerr == NO_AUDIO: rec.update(kind="video_no_audio", error=None)
            else: rec["error"] = aerr + " (video kept)"
    else: rec.update(status="failed", error=err)
    if GET_THUMBNAILS and isinstance(row.get("thumbnail"), str) and row["thumbnail"].startswith("http"):
        try:
            r = http().get(row["thumbnail"], timeout=30)
            if r.status_code == 200 and len(r.content) > 500:
                tf = out_dir / f"{row['video_id']}.jpg"; tf.write_bytes(r.content); rec["thumb_file"] = str(tf.relative_to(ARCHIVE))
        except Exception: pass
    return [("main", rec)] + out

done = read_index()
FAILED_BEFORE = set(done.drop_duplicates("video_id", keep="last").query("status != 'ok'").video_id)
if RUN_ARCHIVE:
    ok_ids = set(done.video_id[done.status == "ok"])
    todo = M[M.keep & ~M.is_hls & ~M.video_id.isin(ok_ids)].copy()
    todo["d"] = todo.duration_s.fillna(1e9)                      # shortest first, services taken in turn
    todo = todo.sort_values("d"); todo["turn"] = todo.groupby("service").cumcount()
    todo = todo.sort_values(["turn", "service"])
    print(f"{len(ok_ids):,} already archived; {len(todo):,} to go ({todo.duration_s.sum()/3600:,.0f} h), "
          f"of which {int(todo.video_id.isin(FAILED_BEFORE).sum()):,} are retries of earlier failures")
    suffix = None
    if PREFER_SMALLEST and len(todo):
        smp = todo.sample(min(30, len(todo)), random_state=0).media_url.tolist()
        wins, tried = learn_rendition(smp)
        print(f"rendition check on {tried} files:", dict(wins) or "no smaller rendition answered (expected if most retries are 404)")
        if wins and wins.most_common(1)[0][1] >= max(3, tried // 3): suffix = wins.most_common(1)[0][0]
        if suffix is None: suffix = "_240p.mp4"   # what the last full run used; falls back to the crawled file if missing
        print("using rendition suffix:", suffix)
    print(f"free disk: {free_gb():,.0f} GB (stops at {RESERVE_GB} GB)")
    run_pool(todo.to_dict("records"), lambda r: download(r, suffix), write_rows, "Step 2")

# %% [markdown]
# ## Step 3: video of the long programmes kept as audio only (resumable; create ARCHIVE/STOP to stop)

# %%
def smallest_url(u):
    """HEAD the small renditions and the crawled file; the smallest that answers 200, or (None, statuses)"""
    m = re.match(RENDITION_RE, u, re.I)
    cands = ([m.group(1) + s for s in LONG_SUFFIXES] if m else []) + [u]
    found, sts = [], []
    for c in dict.fromkeys(cands):
        try:
            r = http().head(c, timeout=20, allow_redirects=True); sts.append(r.status_code)
            n = int(r.headers.get("Content-Length", 0) or 0)
            if r.status_code == 200 and n > 0: found.append((n, c))
        except Exception as e: sts.append(type(e).__name__)
    return (min(found)[1] if found else None), sts

def long_video(row):
    if (ARCHIVE / "STOP").exists(): return None
    out_dir = ARCHIVE / row["service"].replace("+", "_"); out_dir.mkdir(exist_ok=True)
    f = out_dir / f"{row['video_id']}.mp4"
    rec = dict(video_id=row["video_id"], video_file=str(f.relative_to(ARCHIVE)), status="failed", video_bytes=0, checked_at=now())
    u, sts = smallest_url(row["media_url"])
    if not u:
        rec["error"] = "http 404" if 404 in sts else ("no rendition answered: " + ";".join(map(str, sts)))[:120]
        return [("lv", rec)]
    got = fetch([u], f)
    if got is None: return None
    n, sha, u2, err = got
    if n: rec.update(status="ok", video_bytes=n, video_sha1=sha, video_rendition_url=u2, error=None)
    else: rec["error"] = err
    return [("lv", rec)]

if RUN_LONG_VIDEO and KEEP_LONG_VIDEO:
    A = read_index().drop_duplicates("video_id", keep="last")
    LV = read_lv().drop_duplicates("video_id", keep="last")
    have_video = set(LV.video_id[LV.status == "ok"])
    K = M[M.keep & ~M.is_hls].merge(A[["video_id", "status", "kind", "file", "bytes", "sha1", "rendition_url", "checked_at"]],
                                     on="video_id", how="left", suffixes=("_m", ""))
    long_ok = K[(K.status == "ok") & (K.duration_s > AUDIO_ONLY_OVER_S)]
    # repair: long items whose audio extraction failed have the video but no audio; register the video and make the audio
    fix = long_ok[long_ok.kind == "video"]          # kind "video" on a long item = audio missing (v1.5: silent ones become video_no_audio)
    for _, r in fix.iterrows():
        f = ARCHIVE / r.file
        if not f.exists(): print("  repair: file missing", r.file); continue
        if r.video_id not in have_video:
            write_rows("lv", [dict(video_id=r.video_id, video_file=r.file, status="ok", video_bytes=r.bytes, video_sha1=r.sha1,
                                   video_rendition_url=r.rendition_url, checked_at=now())])
        fa, aerr = extract_audio(f)
        if aerr == NO_AUDIO:
            write_rows("main", [dict(video_id=r.video_id, file=r.file, kind="video_no_audio", status="ok", bytes=r.bytes, sha1=r.sha1,
                                     rendition_url=r.rendition_url, checked_at=now())])
            print(f"  repair: {r.video_id} has no audio track; recorded as video_no_audio")
        elif fa:
            write_rows("main", [dict(video_id=r.video_id, file=str(fa.relative_to(ARCHIVE)), kind="audio_only", status="ok",
                                     bytes=fa.stat().st_size, sha1=sha1_file(fa), rendition_url=r.rendition_url, checked_at=now())])
            print(f"  repair: audio extracted for {r.video_id}")
        else: print(f"  repair: audio still fails for {r.video_id}: {aerr}")
    have_video |= set(fix.video_id)
    todo = long_ok[(long_ok.kind == "audio_only") & ~long_ok.video_id.isin(have_video)].copy()
    tried_gone = set(LV.video_id[(LV.status != "ok") & LV.error.fillna("").str.startswith("http 404")])
    todo = todo[~todo.video_id.isin(tried_gone)]          # 404s are not retried every run; rerun Step 2-style retries later if needed
    todo = todo.sort_values("published" if LONG_ORDER == "oldest" else "duration_s", na_position="last")
    print(f"\nStep 3: {len(have_video):,} long items already have video; {len(todo):,} to go ({todo.duration_s.sum()/3600:,.0f} h, "
          f"about {todo.duration_s.sum()/3600*0.15/1000:.2f} TB at 0.15 GB/h), order: {LONG_ORDER}; free disk {free_gb():,.0f} GB")
    run_pool(todo.to_dict("records"), long_video, write_rows, "Step 3")

# %% [markdown]
# # Step 4: manifest with archive details, and SEND THIS BACK

# %%
M = build_manifest()
A = read_index().drop_duplicates("video_id", keep="last")
K = M[M.keep].merge(A[["video_id", "status", "error"]], on="video_id", how="left")
K["archived"] = K.status.eq("ok")
K["long"] = K.duration_s > AUDIO_ONLY_OVER_S
K["has_video_long"] = K.long & K.get("video_file", pd.Series(index=K.index, dtype=object)).notna()
S = K.groupby("service").agg(kept_pages=("video_id", "size"), kept_hours=("duration_s", lambda s: round(s.sum() / 3600, 1)),
                             archived=("archived", "sum"),
                             archived_hours=("duration_s", lambda s: round(s[K.loc[s.index, "archived"]].sum() / 3600, 1)),
                             GB=("bytes", lambda s: round(s.fillna(0).sum() / 1e9, 1)), failed=("status", lambda s: int((s == "failed").sum())),
                             long_items=("long", "sum"), long_with_video=("has_video_long", "sum"))
if "video_bytes" in K: S["long_video_GB"] = K.groupby("service").video_bytes.apply(lambda s: round(s.fillna(0).sum() / 1e9, 1))
S.loc["total"] = S.sum(numeric_only=True)
print("=== VOA video manifest ===")
print(f"{len(M):,} pages; kept {int(M.keep.sum()):,}; excluded:", M.exclude_reason[M.exclude_reason != ""].value_counts().to_dict())
print("\n=== archive ===")
print(S.to_string())
print("\navailability of kept items:", M[M.keep].availability.value_counts(dropna=False).to_dict())
R = K[K.video_id.isin(FAILED_BEFORE)]
if len(R):
    print(f"\n=== retry of the {len(R):,} items that had failed before this run ===")
    print(f"now archived: {int(R.archived.sum()):,}; still failing: {int((~R.archived).sum()):,}")
    print("still failing, by error:", R[~R.archived].error.fillna("?").str[:40].value_counts().head(5).to_dict())
    print("still failing, by service:", R[~R.archived].service.value_counts().to_dict())
    print("last checked:", M[M.video_id.isin(R.video_id)].last_checked.dropna().max())
LV = read_lv().drop_duplicates("video_id", keep="last")
if len(LV):
    print(f"\n=== long-programme video (Step 3) ===\nsaved: {int((LV.status == 'ok').sum()):,} files, {LV.video_bytes.sum()/1e9:,.1f} GB; "
          f"failed: {int((LV.status != 'ok').sum()):,}", LV[LV.status != "ok"].error.fillna("?").str[:30].value_counts().head(4).to_dict())
print(f"\nfree disk now: {free_gb():,.0f} GB")
print("saved:", RELEASE / "video_manifest.parquet", "| archive:", ARCHIVE)
