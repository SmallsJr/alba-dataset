# %% [markdown]
# # VOA African-language video: build a manifest (read-only crawl, no video downloaded)
#
# v1.3 (22 Oct 2026): adds VOA Bambara (voabambara.com) and VOA Lingala (voalingala.com), found by video_voa_scoping v2.1. The eight
# original sites are already crawled and are skipped (resume), so only the two new sites are fetched (about 9,000 video pages, ~2 h).
# After this, rerun video_voa_archive v1.4 (NOT v1.3: v1.3 would renumber the existing video IDs).
#
# For every video page listed in the video sitemaps of the VOA services, records: page URL and VOA item ID, title, short description and
# page text, publication date, declared page language, video file URL(s), duration, file size (HEAD request), thumbnail, and whether the page
# credits a news agency (AP, Reuters, AFP...), since agency footage is not VOA's own work and is not public domain.
# Then runs GlotLID on each page's text, so Studio 7 (Shona, Ndebele, English) and Central Africa (Kinyarwanda, Kirundi) can be split by language.
#
# Polite: follows robots.txt, one request per second per host, identifies itself. Resumable: each site saves its progress every 500 pages.

# %%
print("video_voa_manifest version 1.3 (22 Oct 2026, 17:45)")
# ===================== CONFIG =====================
from pathlib import Path
SERVICES = {"swa": "https://www.voaswahili.com", "hau": "https://www.voahausa.com", "amh": "https://amharic.voanews.com",
            "orm": "https://www.voaafaanoromoo.com", "tir": "https://tigrigna.voanews.com", "som": "https://www.voasomali.com",
            "kin+run": "https://www.radiyoyacuvoa.com", "sna+nde": "https://www.voazimbabwe.com",
            "bam": "https://www.voabambara.com", "lin": "https://www.voalingala.com"}          # v1.3
OUT = Path("./alba_data/video_scoping/voa_manifest")
USER_AGENT = "ALBA research (University of Southampton; read-only, rate-limited)"
DELAY_S = 1.0               # per host
HEAD_MEDIA = False          # file sizes: off by default; all eight sites share one video server, so size checks made the crawl ~4x slower
SAVE_EVERY = 100           # also how often progress is printed
MAX_PAGES_PER_SITE = None   # e.g. 200 for a trial run
RUN_LID = True
# ===================================================
import re, os, gzip, json, time, threading, html as htmlmod
from urllib.parse import urljoin, urlparse
from urllib import robotparser
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
try: OUT.mkdir(parents=True, exist_ok=True)
except Exception: OUT = Path.home() / "results" / "alba" / "video_scoping" / "voa_manifest"; OUT.mkdir(parents=True, exist_ok=True)

_locks, _last, _glock = {}, {}, threading.Lock()
RUN_TAG = time.strftime("%Y%m%d%H%M%S") + f"_{os.getpid()}"
_local = threading.local()
def session():
    if not hasattr(_local, "s"): _local.s = requests.Session(); _local.s.headers["User-Agent"] = USER_AGENT
    return _local.s
def get(url, method="GET"):
    host = urlparse(url).netloc
    with _glock: lock = _locks.setdefault(host, threading.Lock())
    with lock:                                   # one request at a time per host, DELAY_S apart
        wait = DELAY_S - (time.time() - _last.get(host, 0))
        if wait > 0: time.sleep(wait)
        try: r = session().request(method, url, timeout=30, allow_redirects=True)
        except Exception as e: r = e
        _last[host] = time.time()
    return r
def body(r):
    if not isinstance(r, requests.Response) or r.status_code != 200: return ""
    data = r.content
    if data[:2] == b"\x1f\x8b":
        try: data = gzip.decompress(data)
        except Exception: pass
    return data.decode("utf-8", "replace")

def tag(block, name):
    m = re.search(rf"<{name}[^>]*>(.*?)</{name}>", block, re.S | re.I)
    if not m: return None
    v = re.sub(r"^<!\[CDATA\[|\]\]>$", "", m.group(1).strip())
    return htmlmod.unescape(v).strip()
def parse_sitemap(xml):
    if re.search(r"<sitemapindex", xml, re.I): return "index", re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml, re.I)
    rows = []
    for b in re.findall(r"<url>(.*?)</url>", xml, re.S | re.I):
        if not re.search(r"<video:video", b, re.I): continue          # video pages only (tagged by VOA itself)
        v = re.search(r"<video:video>(.*?)</video:video>", b, re.S | re.I); v = v.group(1) if v else ""
        rows.append(dict(url=tag(b, "loc"), lastmod=tag(b, "lastmod"), sm_title=tag(v, "video:title"), sm_description=tag(v, "video:description"),
                         sm_content_loc=tag(v, "video:content_loc"), sm_duration=tag(v, "video:duration"),
                         sm_published=tag(v, "video:publication_date"), sm_thumbnail=tag(v, "video:thumbnail_loc")))
    return "urlset", rows

AGENCY = re.compile(r"Associated Press|AP Photo|AP Video|\(AP\)|\bReuters\b|\bAFP\b|Agence France|\bGetty\b|\bEPA\b")
def iso_dur(s):
    m = re.match(r"P(?:T)?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$", s or "")
    return (int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3) or 0)) if m and any(m.groups()) else None
def page_facts(page, url):
    meta = lambda prop: (re.search(rf"""<meta[^>]+(?:property|name)=["']{prop}["'][^>]+content=["']([^"']*)["']""", page, re.I) or [None, None])[1]
    vids = re.findall(r"""(?:src|href|content|data-src|data-url)=["']([^"']+\.(?:mp4|m3u8|webm)(?:\?[^"']*)?)["']""", page, re.I)
    vids = list(dict.fromkeys(urljoin(url, v) for v in vids))
    mp4 = [v for v in vids if ".mp4" in v.lower()]
    best = sorted(mp4, key=lambda v: (("hq" in v.lower()) or ("720" in v) or ("1080" in v)), reverse=True)[:1] or vids[:1]
    dur = None
    for m in re.findall(r'"duration"\s*:\s*"([^"]+)"', page): dur = dur or iso_dur(m)
    dur = dur or (float(meta("video:duration")) if (meta("video:duration") or "").replace(".", "").isdigit() else None)
    clean = re.sub(r"<script.*?</script>|<style.*?</style>", " ", page, flags=re.S | re.I)
    paras = [re.sub(r"\s+", " ", htmlmod.unescape(re.sub(r"<[^>]+>", " ", p))).strip() for p in re.findall(r"<p[^>]*>(.*?)</p>", clean, re.S | re.I)]
    text = " ".join(p for p in paras if p)[:4000]
    pub = re.search(r"""<time[^>]+datetime=["']([^"']+)["']|"datePublished"\s*:\s*"([^"]+)\"""", page)
    lang = re.search(r"""<html[^>]+lang=["']([^"']+)["']""", page, re.I)
    return dict(title=htmlmod.unescape(meta("og:title") or "") or None, description=htmlmod.unescape(meta("og:description") or meta("description") or "") or None,
                text=text or None, text_words=len(text.split()), published=(pub.group(1) or pub.group(2)) if pub else None,
                html_lang=lang.group(1) if lang else None, media_url=best[0] if best else None, n_media_urls=len(vids),
                duration_s=dur, thumbnail=meta("og:image"), agency_credit=bool(AGENCY.search(clean)))

# %% [markdown]
# ## Step 1: crawl each site (sites in parallel, one request per second per site)

# %%
def crawl(lg, site):
    host = urlparse(site).netloc; sdir = OUT / host; sdir.mkdir(exist_ok=True)
    rp = robotparser.RobotFileParser(); rtxt = body(get(urljoin(site, "/robots.txt"))); rp.parse(rtxt.splitlines())
    lst = sdir / "video_urls.parquet"
    if lst.exists(): V = pd.read_parquet(lst)
    else:
        maps = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", rtxt) or [urljoin(site, "/sitemap.xml")]
        seen, queue, rows = set(), list(maps), []
        while queue:
            sm = queue.pop(0)
            if sm in seen: continue
            seen.add(sm); kind, items = parse_sitemap(body(get(sm)))
            (queue.extend if kind == "index" else rows.extend)(items)
        V = pd.DataFrame(rows).drop_duplicates("url") if rows else pd.DataFrame(columns=["url"])
        V.to_parquet(lst, index=False)
        print(f"[{lg}] {host}: {len(seen)} sitemaps, {len(V):,} video pages listed", flush=True)
    done = set()
    for f in sdir.glob("part_*.parquet"): done |= set(pd.read_parquet(f, columns=["url"]).url)
    todo = [r for r in V.to_dict("records") if r["url"] not in done]
    if MAX_PAGES_PER_SITE: todo = todo[: max(0, MAX_PAGES_PER_SITE - len(done))]
    buf, k, t0 = [], len(list(sdir.glob("part_*.parquet"))), time.time()
    for i, r in enumerate(todo):
        rec = dict(service=lg, site=host, **r)
        m = re.search(r"/(\d{5,})\.html", r["url"]); rec["voa_id"] = m.group(1) if m else None
        if rtxt and not rp.can_fetch(USER_AGENT, r["url"]): rec["status"] = "robots_disallow"
        else:
            p = get(r["url"]); rec["status"] = p.status_code if isinstance(p, requests.Response) else type(p).__name__
            pg = body(p)
            if pg: rec.update(page_facts(pg, r["url"]))
            media = rec.get("media_url") or r.get("sm_content_loc")
            rec["media_url"] = media
            if HEAD_MEDIA and media and media.lower().split("?")[0].endswith(".mp4"):
                h = get(media, method="HEAD")
                if isinstance(h, requests.Response):
                    rec["media_status"] = h.status_code
                    cl = h.headers.get("Content-Length"); rec["media_bytes"] = int(cl) if cl and cl.isdigit() else None
                else: rec["media_status"] = type(h).__name__
        rec["duration_s"] = rec.get("duration_s") or (float(r["sm_duration"]) if (r.get("sm_duration") or "").replace(".", "").isdigit() else None)
        buf.append(rec)
        if len(buf) >= SAVE_EVERY or i == len(todo) - 1:
            # unique name per run, so two runs can never overwrite each other's parts
            pd.DataFrame(buf).to_parquet(sdir / f"part_{RUN_TAG}_{k:04d}.parquet", index=False); k += 1; buf = []
            print(f"[{lg}] {host}: {i+1:,}/{len(todo):,} pages ({(time.time()-t0)/60:.0f} min)", flush=True)
    return lg

with ThreadPoolExecutor(max_workers=len(SERVICES)) as ex:
    for f in [ex.submit(crawl, lg, s) for lg, s in SERVICES.items()]:
        try: print("finished", f.result(), flush=True)
        except Exception as e: print("site failed:", type(e).__name__, str(e)[:200], flush=True)

# %% [markdown]
# ## Step 2: language ID on page text, then the summary

# %%
M = pd.concat([pd.read_parquet(f) for f in OUT.glob("*/part_*.parquet")], ignore_index=True) if any(OUT.glob("*/part_*.parquet")) else pd.DataFrame()
if len(M):
    n0 = len(M); M = M.drop_duplicates("url", keep="last").reset_index(drop=True)     # a page crawled twice is kept once
    print(f"{n0:,} rows read, {len(M):,} distinct video pages")
    for lg, site in SERVICES.items():
        lst = OUT / urlparse(site).netloc / "video_urls.parquet"
        if lst.exists():
            missing = len(set(pd.read_parquet(lst, columns=["url"]).url) - set(M.url[M.service == lg]))
            print(f"  {lg}: {missing:,} listed pages not yet crawled" + ("  -> run Step 1 again" if missing else ""))
if len(M) and RUN_LID:
    try:
        try: import fasttext
        except ImportError:
            import os; os.system("pip install -q fasttext-wheel || pip install -q fasttext"); import fasttext
        from huggingface_hub import hf_hub_download
        model = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
        txt = (M.title.fillna("") + ". " + M.description.fillna("") + " " + M.text.fillna("")).str.replace(r"\s+", " ", regex=True).str.slice(0, 600)
        ok = txt.str.split().str.len() >= 3
        labs, probs = model.predict(txt[ok].tolist())
        M.loc[ok, "lid"] = [l[0].replace("__label__", "").split("_")[0] for l in labs]
        M.loc[ok, "lid_prob"] = [float(p[0]) for p in probs]
    except Exception as e:
        print("language ID skipped:", type(e).__name__, str(e)[:150])
if len(M):
    M["year"] = pd.to_datetime(M.published.fillna(M.get("sm_published")), errors="coerce", utc=True).dt.year
    M["playable"] = M.get("media_status", pd.Series(index=M.index, dtype=float)).isin([200, 206])
    M.to_parquet(OUT / "voa_video_manifest.parquet", index=False)
    by_site = M.groupby("service").agg(pages=("url", "size"), page_ok=("status", lambda s: int((s == 200).sum())),
        with_media=("media_url", lambda s: int(s.notna().sum())), playable=("playable", "sum"),
        hours=("duration_s", lambda s: round(s.sum() / 3600, 1)), with_duration=("duration_s", lambda s: int(s.notna().sum())),
        **({"TB": ("media_bytes", lambda s: round(s.sum() / 1e12, 2))} if "media_bytes" in M else {}),
        agency=("agency_credit", "sum"), median_words=("text_words", "median"), first=("year", "min"), last=("year", "max")).reset_index()
    by_lang = M.groupby(["service", "lid"]).size().rename("pages").reset_index().sort_values(["service", "pages"], ascending=[True, False]) \
        if "lid" in M else pd.DataFrame()
    per_year = M.pivot_table(index="service", columns="year", values="url", aggfunc="size", fill_value=0) if M.year.notna().any() else pd.DataFrame()
    by_site.to_csv(OUT / "summary_by_service.csv", index=False)

# %% [markdown]
# # SEND THIS BACK

# %%
if len(M):
    print(by_site.to_string(index=False))
    if len(by_lang): print("\nlanguage ID of page text (top 4 per service):"); print(by_lang.groupby("service").head(4).to_string(index=False))
    if len(per_year): print("\nvideo pages per year:"); print(per_year.to_string())
    print("\nmanifest:", OUT / "voa_video_manifest.parquet", f"({len(M):,} rows)")
else:
    print("nothing crawled yet")