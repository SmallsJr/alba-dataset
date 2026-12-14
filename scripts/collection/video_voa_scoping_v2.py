# %% [markdown]
# # Video scoping v2: VOA's other African-language programmes (read-only)
#
# Version 1 scoped the eight VOA African services that have their own websites. Five more African languages (Lingala, Sango, Wolof,
# Bambara, Fulfulde/Fulani) have no site of their own: they are programmes inside VOA Afrique (www.voaafrique.com), mostly radio.
# French, English and Portuguese to Africa are left out on purpose.
#
# What this does, politely (1 s between requests, robots.txt respected, nothing saved except page facts):
#   Step 1: finds VOA Afrique's programme zones (/z/<n> pages) from its home, programme and podcast pages, opens each zone once, and
#           tags it with a language when its title or text names the language or one of its known programmes.
#   Step 2: pages through every tagged zone and collects its episode links (/a/...html) with titles and dates.
#   Step 3: opens a sample of episodes per language: media link (mp3/mp4/m3u8), audio or video, duration, whether the file still answers.
# The result says how many items and roughly how many hours each language has, so we can decide whether to archive them.
# If a zone is missed, add it by hand in MANUAL_ZONES and rerun.

# %%
print("video_voa_scoping version 2 (19 Oct 2026, 19:00)")
# ===================== CONFIG =====================
from pathlib import Path
SITE = "https://www.voaafrique.com"
LANG_KEYWORDS = {   # our code -> words that mark a zone as being in that language (lower case; programme names included)
    "lin": ["lingala"],
    "sag": ["sango", "zia i tene"],
    "wol": ["wolof"],
    "bam": ["bambara", "bamanan", "farafina", "mali kura", "an ba fɔ", "an ba fo"],
    "ful": ["fulfulde", "fulani", "peul", "pulaar", "fula", "fulbe"],
}
MANUAL_ZONES = {}   # e.g. {"https://www.voaafrique.com/z/3575": "bam"} for zones Step 1 misses
SEED_PATHS = ["/", "/programs", "/programs/radio", "/programs/tv", "/podcasts", "/z/3575"]
OUT = Path("./alba_data/video_scoping/voa_extra")
USER_AGENT = "ALBA research scoping (University of Southampton; read-only, rate-limited)"
DELAY_S = 1.0
MAX_ZONES_CHECKED = 400        # zone pages opened in Step 1
MAX_PAGES_PER_ZONE = 300       # listing pages read per zone in Step 2
MAX_MINUTES_STEP2 = 60
SAMPLE_PER_LANG = 25           # episodes opened per language in Step 3
# ===================================================
import re, time, json, random, html as htmlmod
from urllib.parse import urljoin, urlparse, urlencode
from urllib import robotparser
import numpy as np, pandas as pd, requests
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = USER_AGENT
random.seed(0); _last = [0.0]
def get(url, method="GET"):
    wait = DELAY_S - (time.time() - _last[0])
    if wait > 0: time.sleep(wait)
    _last[0] = time.time()
    try: return S.request(method, url, timeout=30, allow_redirects=True)
    except Exception as e: return e
def text_of(r):
    return r.text if isinstance(r, requests.Response) and r.status_code == 200 else ""
def status_of(r):
    return r.status_code if isinstance(r, requests.Response) else type(r).__name__

rp = robotparser.RobotFileParser(); rtxt = text_of(get(urljoin(SITE, "/robots.txt")))
rp.parse(rtxt.splitlines() if rtxt else [])
def allowed(u): return (not rtxt) or rp.can_fetch(USER_AGENT, u)

LINK = re.compile(r"""<a[^>]+href=["']([^"'#]+)["'][^>]*>(.*?)</a>""", re.S | re.I)
def links(page, base):
    out = []
    for h, t in LINK.findall(page):
        t = htmlmod.unescape(re.sub(r"<[^>]+>", " ", t)); t = " ".join(t.split())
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
ZONE_RE = re.compile(r"^https?://(?:www\.)?voaafrique\.com/z/(\d+)/?$", re.I)
ITEM_RE = re.compile(r"^https?://(?:www\.)?voaafrique\.com/a/(?:[^/?#]*/)?(\d{4,})\.html$", re.I)

# %% [markdown]
# ## Step 1: find the programme zones and tag them by language

# %%
zones = {}   # url -> anchor text seen
offsite = set()
for p in SEED_PATHS:
    u = urljoin(SITE, p); r = get(u); pg = text_of(r)
    print(f"seed {p}: {status_of(r)}")
    for h, t in links(pg, u):
        h = h.split("?")[0].rstrip("/")
        if ZONE_RE.match(h): zones.setdefault(h, t)
        elif urlparse(h).netloc and "voaafrique" not in h and which_lang(t + " " + h): offsite.add((h, t))
for z in MANUAL_ZONES: zones.setdefault(z.rstrip("/"), "(manual)")
print(f"{len(zones)} zones found on seed pages")

Z = []
for i, (z, anchor) in enumerate(list(zones.items())[:MAX_ZONES_CHECKED]):
    if not allowed(z): Z.append(dict(zone=z, anchor=anchor, note="robots.txt disallows")); continue
    r = get(z); pg = text_of(r); title = page_title(pg)
    hits = which_lang(anchor + " " + title) or which_lang(visible(pg))
    lg = MANUAL_ZONES.get(z) or (hits[0][0] if hits else None)
    # zones linked from a language zone are worth checking too (sub-programmes)
    for h, t in links(pg, z):
        h = h.split("?")[0].rstrip("/")
        if ZONE_RE.match(h) and h not in zones and len(zones) < MAX_ZONES_CHECKED: zones[h] = t
    Z.append(dict(zone=z, anchor=anchor, title=title, status=status_of(r), lang=lg,
                  matched=";".join(f"{a}:{b}" for a, b in hits), n_items_first_page=sum(bool(ITEM_RE.match(h.split("?")[0])) for h, _ in links(pg, z))))
    if (i + 1) % 50 == 0: print(f"  {i+1} zones checked", flush=True)
Z = pd.DataFrame(Z); Z.to_csv(OUT / "zones.csv", index=False)
LZ = Z[Z.lang.notna()]
print(f"\n{len(Z)} zones checked; {len(LZ)} tagged with one of our languages:")
print(LZ[["lang", "zone", "title", "matched", "n_items_first_page"]].to_string(index=False) if len(LZ) else "  none")
if offsite: print("\nlinks to other sites that name one of the languages:", sorted(offsite)[:20])

# %% [markdown]
# ## Step 2: collect every episode in the tagged zones

# %%
ITEMS = []; t0 = time.time()
for _, z in LZ.iterrows():
    seen, empty_run = set(), 0
    for page_no in range(0, MAX_PAGES_PER_ZONE):
        if time.time() - t0 > MAX_MINUTES_STEP2 * 60: print("  Step 2 time limit reached"); break
        u = z.zone if page_no == 0 else f"{z.zone}?{urlencode({'p': page_no})}"
        pg = text_of(get(u))
        new = []
        for h, t in links(pg, u):
            h = h.split("?")[0]
            if ITEM_RE.match(h) and h not in seen: seen.add(h); new.append((h, t))
        for h, t in new: ITEMS.append(dict(lang=z.lang, zone=z.zone, url=h, item_id=ITEM_RE.match(h).group(1), link_text=t))
        empty_run = 0 if new else empty_run + 1
        if empty_run >= 2: break          # two listing pages with nothing new = end of the zone
    print(f"{z.lang} {z.zone}: {len(seen):,} episodes ({page_no + 1} listing pages)", flush=True)
I = pd.DataFrame(ITEMS, columns=["lang", "zone", "url", "item_id", "link_text"])
I = I.sort_values("link_text", key=lambda s: s.str.len(), ascending=False).drop_duplicates(["lang", "url"])
multi = I.groupby("url").lang.nunique(); I["lang_conflict"] = I.url.map(multi) > 1
I.to_csv(OUT / "items.csv", index=False)
print(f"\n{I.url.nunique():,} distinct episodes; {int(I.lang_conflict.sum())} sit in zones of two languages")

# %% [markdown]
# ## Step 3: open a sample of episodes per language

# %%
MEDIA = re.compile(r"""["'](https?://[^"'\s]+?\.(mp3|m4a|mp4|m3u8)(?:\?[^"'\s]*)?)["']""", re.I)
def duration_s(pg):
    m = re.search(r'"duration"\s*:\s*"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?"', pg)
    if m and any(m.groups()): return sum(int(x or 0) * k for x, k in zip(m.groups(), (3600, 60, 1)))
    m = re.search(r"""(?:data-duration|video:duration|music:duration)["']?\s*(?:=|content=)\s*["']?(\d+)""", pg, re.I)
    return int(m.group(1)) if m else None
SAMP = []
for lg, g in I.groupby("lang"):
    for u in g.sample(min(SAMPLE_PER_LANG, len(g)), random_state=0).url:
        if not allowed(u): continue
        pg = text_of(get(u)); media = MEDIA.findall(pg)
        mu, ext = (media[0] if media else (None, None))
        st = status_of(get(mu, "HEAD")) if mu else None
        date = re.search(r"""<time[^>]+datetime=["']([^"']+)["']|"datePublished"\s*:\s*"([^"]+)\"""", pg)
        lang_attr = re.search(r"""<html[^>]+lang=["']([^"']+)["']""", pg, re.I)
        SAMP.append(dict(lang=lg, url=u, title=page_title(pg)[:80], published=(date.group(1) or date.group(2)) if date else None,
                         media_url=mu, kind=({"mp3": "audio", "m4a": "audio", "mp4": "video", "m3u8": "stream"}.get((ext or "").lower())),
                         media_status=st, duration_s=duration_s(pg), html_lang=lang_attr.group(1) if lang_attr else None))
P = pd.DataFrame(SAMP); P.to_csv(OUT / "sample_items.csv", index=False)

# %% [markdown]
# # SEND THIS BACK

# %%
P["published"] = pd.to_datetime(P.published, errors="coerce", utc=True)
R = []
for lg in LANG_KEYWORDS:
    g, s = I[I.lang == lg], P[P.lang == lg]
    med = s.duration_s.median() if len(s) and s.duration_s.notna().any() else np.nan
    R.append(dict(lang=lg, zones=int((LZ.lang == lg).sum()), episodes=g.url.nunique(), sampled=len(s),
                  media_found=int(s.media_url.notna().sum()), media_ok=int(s.media_status.isin([200, 206]).sum()),
                  audio=int((s.kind == "audio").sum()), video=int((s.kind == "video").sum()), stream=int((s.kind == "stream").sum()),
                  median_min=round(med / 60, 1) if med == med else None,
                  est_hours=round(med * g.url.nunique() / 3600, 0) if med == med else None,
                  first=str(s.published.min())[:10] if s.published.notna().any() else None,
                  last=str(s.published.max())[:10] if s.published.notna().any() else None))
R = pd.DataFrame(R); R.to_csv(OUT / "summary.csv", index=False)
print("=== VOA Afrique African-language programmes (est_hours = median sampled length x episodes, rough) ===")
print(R.to_string(index=False))
print("\n=== tagged zones ===")
print(LZ[["lang", "zone", "title", "matched"]].to_string(index=False) if len(LZ) else "none")
print("\n=== sample, 3 per language ===")
if len(P): print(P.groupby("lang").head(3)[["lang", "title", "published", "kind", "media_status", "duration_s", "html_lang"]].to_string(index=False))
print("\nmedia hosts seen:", P.media_url.dropna().map(lambda u: urlparse(u).netloc).value_counts().head(5).to_dict())
print("saved to", OUT)
