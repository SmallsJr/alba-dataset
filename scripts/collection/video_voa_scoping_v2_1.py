# %% [markdown]
# # Video scoping v2.1: VOA's other African-language programmes (read-only)
#
# v2 found three programme zones on VOA Afrique (Sango 1,212 episodes, Bambara music show 652, Lingala 4) and links to two standalone
# sites, voabambara.com and voalingala.com, but no Wolof or Fulfulde zone; its dates and durations came back empty.
# v2.1 changes:
#   - scopes voabambara.com and voalingala.com as well as voaafrique.com (zones on each, plus a sitemap count on the standalone sites);
#     on a standalone site every zone counts as that site's language unless it names another of ours (Fulani or Wolof could sit there)
#   - Fulani keywords now include its show names, Fula Voices / Daande Fulbe
#   - duration is measured, not guessed: each sampled file is downloaded to a temporary folder, read with ffprobe locally, then deleted
#     (Python requests for the download; ffmpeg never touches HTTPS)
#   - more date patterns, and music programmes are flagged (they are mostly music, not speech)
# Colonial-language services (French, English, Portuguese) stay out. Output goes to video_scoping/voa_extra (v2 files are overwritten).

# %%
print("video_voa_scoping version 2.1 (19 Oct 2026, 19:40)")
# ===================== CONFIG =====================
from pathlib import Path
SITES = {   # site -> default language for all its zones (None = only zones that name one of our languages)
    "https://www.voaafrique.com": None,
    "https://www.voabambara.com": "bam",
    "https://www.voalingala.com": "lin",
}
LANG_KEYWORDS = {   # lower case; programme names included
    "lin": ["lingala", "maponami"],
    "sag": ["sango", "zia i tene"],
    "wol": ["wolof"],
    "bam": ["bambara", "bamanan", "bamanankan", "farafina", "mali kura", "an ba fɔ", "an ba fo"],
    "ful": ["fulfulde", "fulani", "peul", "pulaar", "fula voices", "daande fulbe", "fulbe", "fula"],
}
MUSIC_WORDS = ["music time", "musique", "farafina fɔli", "farafina foli"]
MANUAL_ZONES = {}   # e.g. {"https://www.voaafrique.com/z/3575": "bam"}
SEED_PATHS = ["/", "/programs", "/programs/radio", "/programs/tv", "/podcasts"]
OUT = Path("./alba_data/video_scoping/voa_extra")
TMP = OUT / "_tmp_media"
USER_AGENT = "ALBA research scoping (University of Southampton; read-only, rate-limited)"
DELAY_S = 1.0
MAX_ZONES_PER_SITE = 300
MAX_PAGES_PER_ZONE = 300
MAX_MINUTES_STEP2 = 120
MAX_SITEMAPS = 300
SAMPLE_PER_LANG = 25
MAX_SAMPLE_MB = 120          # sampled files larger than this are not downloaded (size still recorded)
# ===================================================
import re, time, json, random, shutil, subprocess, html as htmlmod
from urllib.parse import urljoin, urlparse, urlencode
from urllib import robotparser
import numpy as np, pandas as pd, requests
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = USER_AGENT
random.seed(0); _last = {}
def get(url, method="GET", **kw):
    host = urlparse(url).netloc
    wait = DELAY_S - (time.time() - _last.get(host, 0))
    if wait > 0: time.sleep(wait)
    _last[host] = time.time()
    try: return S.request(method, url, timeout=60, allow_redirects=True, **kw)
    except Exception as e: return e
def text_of(r): return r.text if isinstance(r, requests.Response) and r.status_code == 200 else ""
def status_of(r): return r.status_code if isinstance(r, requests.Response) else type(r).__name__

ROBOTS = {}
def allowed(u):
    host = urlparse(u).scheme + "://" + urlparse(u).netloc
    if host not in ROBOTS:
        rp = robotparser.RobotFileParser(); t = text_of(get(host + "/robots.txt")); rp.parse(t.splitlines() if t else [])
        ROBOTS[host] = (rp, bool(t), t)
    rp, has, _ = ROBOTS[host]
    return (not has) or rp.can_fetch(USER_AGENT, u)

LINK = re.compile(r"""<a[^>]+href=["']([^"'#]+)["'][^>]*>(.*?)</a>""", re.S | re.I)
def links(page, base):
    out = []
    for h, t in LINK.findall(page):
        t = " ".join(htmlmod.unescape(re.sub(r"<[^>]+>", " ", t)).split())
        out.append((urljoin(base, h), t))
    return out
def visible(page, n=4000):
    t = re.sub(r"<script.*?</script>|<style.*?</style>|<nav.*?</nav>|<header.*?</header>|<footer.*?</footer>", " ", page, flags=re.S | re.I)
    return " ".join(htmlmod.unescape(re.sub(r"<[^>]+>", " ", t)).split())[:n].lower()
def page_title(page):
    m = re.search(r"<title>(.*?)</title>", page, re.S | re.I)
    return " ".join(htmlmod.unescape(m.group(1)).split()) if m else ""
def which_lang(s):
    s = s.lower(); hits = []
    for lg, kws in LANG_KEYWORDS.items():
        for k in kws:
            if re.search(r"(?<![a-zà-ÿɔɛ])" + re.escape(k) + r"(?![a-zà-ÿɔɛ])", s): hits.append((lg, k)); break
    return hits
def zone_re(site): return re.compile(r"^" + re.escape(site).replace(r"www\.", r"(?:www\.)?") + r"/z/(\d+)/?$", re.I)
def item_re(site): return re.compile(r"^" + re.escape(site).replace(r"www\.", r"(?:www\.)?") + r"/a/(?:[^/?#]*/)?(\d{4,})\.html$", re.I)

# %% [markdown]
# ## Step 1: find the programme zones on each site and tag them by language

# %%
ZR, OFFSITE = [], set()
for site, default in SITES.items():
    ZRE = zone_re(site); IRE = item_re(site)
    home = get(site); print(f"\n{site}: home {status_of(home)} -> {getattr(home, 'url', None)}")
    zones = {}
    for p in SEED_PATHS:
        u = urljoin(site, p); pg = text_of(get(u))
        for h, t in links(pg, u):
            h = h.split("?")[0].rstrip("/")
            if ZRE.match(h): zones.setdefault(h, t)
            elif urlparse(h).netloc and urlparse(h).netloc not in site and which_lang(t + " " + h): OFFSITE.add((h, t))
    for z, lg in MANUAL_ZONES.items():
        if z.startswith(site.replace("www.", "")) or z.startswith(site): zones.setdefault(z.rstrip("/"), "(manual)")
    checked = 0
    for z in list(zones):
        if checked >= MAX_ZONES_PER_SITE: break
        anchor = zones[z]; checked += 1
        if not allowed(z): ZR.append(dict(site=site, zone=z, anchor=anchor, note="robots.txt disallows")); continue
        r = get(z); pg = text_of(r); title = page_title(pg)
        hits = which_lang(anchor + " " + title) or which_lang(visible(pg))
        lg = MANUAL_ZONES.get(z) or (hits[0][0] if hits else default)
        for h, t in links(pg, z):
            h = h.split("?")[0].rstrip("/")
            if ZRE.match(h) and h not in zones: zones[h] = t
        ZR.append(dict(site=site, zone=z, anchor=anchor, title=title, status=status_of(r), lang=lg,
                       matched=";".join(f"{a}:{b}" for a, b in hits) or ("site default" if lg else ""),
                       music=any(w in (anchor + " " + title).lower() for w in MUSIC_WORDS),
                       n_items_first_page=sum(bool(IRE.match(h.split("?")[0])) for h, _ in links(pg, z))))
    print(f"  {checked} zones checked")
Z = pd.DataFrame(ZR); Z.to_csv(OUT / "zones.csv", index=False)
LZ = Z[Z.lang.notna() & (Z.get("status", 200) == 200)]
print(f"\n{len(LZ)} zones tagged with one of our languages")
if OFFSITE: print("other sites that name one of the languages:", sorted(OFFSITE)[:20])

# %% [markdown]
# ## Step 1b: sitemap count on the standalone sites (cross-check on what the zones hold)

# %%
LOC = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.I); URLB = re.compile(r"<url>(.*?)</url>", re.S | re.I)
LASTMOD = re.compile(r"<lastmod>\s*([^<\s]+)\s*</lastmod>", re.I)
SM = []
for site, default in SITES.items():
    if default is None: continue
    allowed(site)                                   # loads robots.txt
    rtxt = ROBOTS[urlparse(site).scheme + "://" + urlparse(site).netloc][2]
    queue = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", rtxt) or [urljoin(site, "/sitemap.xml")]
    seen, rows, t0 = set(), [], time.time()
    while queue and len(seen) < MAX_SITEMAPS and time.time() - t0 < 10 * 60:
        sm = queue.pop(0)
        if sm in seen: continue
        seen.add(sm); r = get(sm); x = text_of(r)
        if isinstance(r, requests.Response) and r.content[:2] == b"\x1f\x8b":
            import gzip; x = gzip.decompress(r.content).decode("utf-8", "replace")
        if re.search(r"<sitemapindex", x, re.I): queue.extend(LOC.findall(x)); continue
        for b in URLB.findall(x):
            m = LOC.search(b)
            if m: lm = LASTMOD.search(b); rows.append((m.group(1), lm.group(1) if lm else None,
                                                     bool(re.search(r"<video:|<audio:", b, re.I))))
    U = pd.DataFrame(rows, columns=["url", "lastmod", "media_tag"]).drop_duplicates("url")
    U["item"] = U.url.str.contains(r"/a/(?:[^/]*/)?\d{4,}\.html$")
    d = pd.to_datetime(U.lastmod, errors="coerce", utc=True)
    SM.append(dict(site=site, lang=default, sitemaps_read=len(seen), urls=len(U), item_urls=int(U.item.sum()),
                   media_tagged=int(U.media_tag.sum()), first=str(d.min())[:10] if d.notna().any() else None,
                   last=str(d.max())[:10] if d.notna().any() else None))
    U.to_csv(OUT / f"sitemap_{urlparse(site).netloc}.csv", index=False)
SM = pd.DataFrame(SM); print(SM.to_string(index=False) if len(SM) else "no standalone sites")

# %% [markdown]
# ## Step 2: collect every episode in the tagged zones

# %%
ITEMS = []; t0 = time.time()
for _, z in LZ.iterrows():
    IRE = item_re(z.site); seen, empty_run, page_no = set(), 0, 0
    for page_no in range(MAX_PAGES_PER_ZONE):
        if time.time() - t0 > MAX_MINUTES_STEP2 * 60: print("  Step 2 time limit reached"); break
        u = z.zone if page_no == 0 else f"{z.zone}?{urlencode({'p': page_no})}"
        new = []
        for h, t in links(text_of(get(u)), u):
            h = h.split("?")[0]
            if IRE.match(h) and h not in seen: seen.add(h); new.append((h, t))
        ITEMS += [dict(site=z.site, lang=z.lang, zone=z.zone, music=z.music, url=h, link_text=t) for h, t in new]
        empty_run = 0 if new else empty_run + 1
        if empty_run >= 2: break
    print(f"{z.lang} {z.zone} ({z.title[:40]}): {len(seen):,} episodes", flush=True)
I = pd.DataFrame(ITEMS, columns=["site", "lang", "zone", "music", "url", "link_text"])
I["item_id"] = I.url.str.extract(r"(\d{4,})\.html$", expand=False)
I = I.sort_values("link_text", key=lambda s: s.str.len(), ascending=False).drop_duplicates(["lang", "item_id"])
I["lang_conflict"] = I.item_id.map(I.groupby("item_id").lang.nunique()) > 1
I.to_csv(OUT / "items.csv", index=False)
print(f"\n{I.item_id.nunique():,} distinct episodes; {int(I.lang_conflict.sum())} sit in zones of two languages")

# %% [markdown]
# ## Step 3: sample episodes per language; download each sampled file, measure it locally, delete it

# %%
MEDIA = re.compile(r"""["'](https?://[^"'\s]+?\.(mp3|m4a|mp4|m3u8)(?:\?[^"'\s]*)?)["']""", re.I)
DATE = re.compile(r"""<time[^>]+datetime=["']([^"']+)["']|"(?:datePublished|uploadDate|dateCreated)"\s*:\s*"([^"]+)"|"""
                  r"""property=["']article:published_time["'][^>]+content=["']([^"']+)["']|"pubDate"\s*:\s*"([^"]+)\"""", re.I)
def ffprobe_s(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=120)
    try: return float(p.stdout.strip())
    except Exception: return None
SAMP = []
for (lg, music), g in I.groupby(["lang", "music"]):
    for _, row in g.sample(min(SAMPLE_PER_LANG, len(g)), random_state=0).iterrows():
        u = row.url
        if not allowed(u): continue
        pg = text_of(get(u)); media = MEDIA.findall(pg); mu, ext = media[0] if media else (None, None)
        d = DATE.search(pg); pub = next((x for x in d.groups() if x), None) if d else None
        rec = dict(lang=lg, music=music, url=u, title=page_title(pg)[:80], published=pub, media_url=mu,
                   kind={"mp3": "audio", "m4a": "audio", "mp4": "video", "m3u8": "stream"}.get((ext or "").lower()),
                   media_status=None, mb=None, duration_s=None)
        if mu and rec["kind"] != "stream":
            h = get(mu, "HEAD"); rec["media_status"] = status_of(h)
            size = int(h.headers.get("Content-Length", 0)) if isinstance(h, requests.Response) else 0
            rec["mb"] = round(size / 1e6, 1) if size else None
            if rec["media_status"] == 200 and (not size or size < MAX_SAMPLE_MB * 1e6):
                f = TMP / f"s{len(SAMP)}.{ext}"
                try:
                    with get(mu, stream=True) as r, open(f, "wb") as fh:
                        for b in r.iter_content(1 << 20): fh.write(b)
                    rec["duration_s"] = ffprobe_s(f)
                except Exception as e: rec["note"] = type(e).__name__
                finally: f.unlink(missing_ok=True)
        SAMP.append(rec)
    print(f"  sampled {lg}{' (music)' if music else ''}", flush=True)
shutil.rmtree(TMP, ignore_errors=True)
P = pd.DataFrame(SAMP); P.to_csv(OUT / "sample_items.csv", index=False)

# %% [markdown]
# # SEND THIS BACK

# %%
P["published"] = pd.to_datetime(P.published, errors="coerce", utc=True, format="mixed")
R = []
for (lg, music), g in I.groupby(["lang", "music"]):
    s = P[(P.lang == lg) & (P.music == music)]
    med = s.duration_s.median() if s.duration_s.notna().any() else np.nan
    n = g.item_id.nunique()
    R.append(dict(lang=lg, music=music, zones=int(((LZ.lang == lg) & (LZ.music == music)).sum()), episodes=n, sampled=len(s),
                  media_ok=int((s.media_status == 200).sum()), dead=int(s.media_status.isin([403, 404, 410]).sum()),
                  audio=int((s.kind == "audio").sum()), video=int((s.kind == "video").sum()), stream=int((s.kind == "stream").sum()),
                  median_min=round(med / 60, 1) if med == med else None, median_mb=s.mb.median() if s.mb.notna().any() else None,
                  est_hours=round(med * n * s.media_status.eq(200).mean() / 3600) if med == med and len(s) else None,
                  first=str(s.published.min())[:10] if s.published.notna().any() else None,
                  last=str(s.published.max())[:10] if s.published.notna().any() else None))
R = pd.DataFrame(R); R.to_csv(OUT / "summary.csv", index=False)
print("=== VOA African-language programmes outside the eight services ===")
print("(est_hours = median measured length x episodes x share still online; rough)")
print(R.to_string(index=False))
for lg in LANG_KEYWORDS:
    if lg not in set(R.lang): print(f"{lg}: no zone found")
print("\n=== tagged zones ===")
print(LZ[["site", "lang", "zone", "title", "matched", "music", "n_items_first_page"]].to_string(index=False))
if len(SM): print("\n=== sitemaps of the standalone sites ===\n" + SM.to_string(index=False))
print("\n=== sample, 3 per group ===")
if len(P): print(P.groupby(["lang", "music"]).head(3)[["lang", "title", "published", "kind", "media_status", "mb", "duration_s"]].to_string(index=False))
print("\nmedia hosts:", P.media_url.dropna().map(lambda u: urlparse(u).netloc).value_counts().head(5).to_dict())
print("saved to", OUT)
