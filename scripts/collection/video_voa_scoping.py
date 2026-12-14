# %% [markdown]
# # Video scoping: is the VOA African-language video archive still online? (read-only)
#
# Voice of America's own video is US government work and, per VOA's terms, in the public domain (footage it licenses from agencies such as
# AP or Reuters is not). If the African services' archives are still reachable, they are the one legally clean source of African-language
# news video at scale. This script measures that, politely: it reads robots.txt and the sitemaps of each service, counts video pages and
# their dates, then opens a small sample of video pages to check that the video still plays and whether captions or text come with it.
# Nothing is downloaded except the pages and sitemaps themselves (a HEAD request checks each video file; no video is saved).

# %%
print("video_voa_scoping version 1 (9 Oct 2026, 16:45)")
# ===================== CONFIG =====================
from pathlib import Path
SERVICES = {   # our language code -> VOA service site(s)
    "swa": ["https://www.voaswahili.com"],
    "hau": ["https://www.voahausa.com"],
    "amh": ["https://amharic.voanews.com"],
    "orm": ["https://www.voaafaanoromoo.com"],
    "tir": ["https://tigrigna.voanews.com"],
    "som": ["https://www.voasomali.com"],
    "kin+run": ["https://www.radiyoyacuvoa.com"],       # VOA Central Africa: Kinyarwanda and Kirundi
    "sna+nde": ["https://www.voazimbabwe.com"],         # Studio 7: Shona and Ndebele (and English)
}
OUT = Path("./alba_data/video_scoping")
USER_AGENT = "ALBA research scoping (University of Southampton; read-only, rate-limited)"
DELAY_S = 1.0               # pause between requests to the same site
MAX_SITEMAPS = 300          # child sitemaps read per site
MAX_MINUTES_PER_SITE = 8
SAMPLE_PAGES = 15           # video pages opened per site, spread across dates
# ===================================================
import re, io, gzip, json, time, random, collections
from urllib.parse import urljoin, urlparse
from urllib import robotparser
import pandas as pd, requests
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
try: OUT.mkdir(parents=True, exist_ok=True)
except Exception: OUT = Path.home() / "results" / "alba" / "video_scoping"; OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = USER_AGENT
random.seed(0)
_last = {}
def get(url, method="GET", **kw):
    host = urlparse(url).netloc
    wait = DELAY_S - (time.time() - _last.get(host, 0))
    if wait > 0: time.sleep(wait)
    _last[host] = time.time()
    try:
        r = S.request(method, url, timeout=30, allow_redirects=True, **kw)
        return r
    except Exception as e:
        return e

def body(r):
    if not isinstance(r, requests.Response) or r.status_code != 200: return ""
    data = r.content
    if data[:2] == b"\x1f\x8b":
        try: data = gzip.decompress(data)
        except Exception: pass
    return data.decode("utf-8", "replace")

LOC = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.I)
URLBLOCK = re.compile(r"<url>(.*?)</url>", re.S | re.I)
LASTMOD = re.compile(r"<lastmod>\s*([^<\s]+)\s*</lastmod>", re.I)
def parse_sitemap(xml):
    """returns ('index', [child urls]) or ('urlset', [(url, lastmod, is_video)])"""
    if re.search(r"<sitemapindex", xml, re.I): return "index", LOC.findall(xml)
    rows = []
    for b in URLBLOCK.findall(xml):
        m = LOC.search(b)
        if not m: continue
        lm = LASTMOD.search(b)
        rows.append((m.group(1), lm.group(1) if lm else None, bool(re.search(r"<video:video|<video:content_loc|<video:player_loc", b, re.I))))
    return "urlset", rows

VIDEO_URL = re.compile(r"/(?:v|video|videos|av)/|/a/[^/]*video", re.I)
def page_facts(html, base):
    vids = set(re.findall(r"""(?:src|href|content)=["']([^"']+\.(?:mp4|m3u8|webm)(?:\?[^"']*)?)["']""", html, re.I))
    vids |= set(re.findall(r"""<meta[^>]+property=["']og:video(?::url|:secure_url)?["'][^>]+content=["']([^"']+)["']""", html, re.I))
    vids |= set(re.findall(r"""data-(?:src|url|video-url|sdkurl)=["']([^"']+\.(?:mp4|m3u8)[^"']*)["']""", html, re.I))
    caps = re.findall(r"""<track[^>]+kind=["'](?:captions|subtitles)["']|\.vtt\b|\.srt\b""", html, re.I)
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S | re.I)
    paras = re.findall(r"<p[^>]*>(.*?)</p>", text, re.S | re.I)
    words = sum(len(re.sub(r"<[^>]+>", " ", p).split()) for p in paras)
    date = re.search(r"""<time[^>]+datetime=["']([^"']+)["']|"datePublished"\s*:\s*"([^"]+)\"""", html)
    lang = re.search(r"""<html[^>]+lang=["']([^"']+)["']""", html, re.I)
    return dict(video_links=[urljoin(base, v) for v in vids][:3], has_captions=bool(caps), text_words=words,
                published=(date.group(1) or date.group(2)) if date else None, html_lang=lang.group(1) if lang else None)

# %% [markdown]
# ## Step 1 and 2: sitemaps per service, then a sample of video pages

# %%
SUMMARY, SAMPLES = [], []
for lg, sites in SERVICES.items():
    for site in sites:
        t0 = time.time(); host = urlparse(site).netloc
        rec = dict(language=lg, site=host)
        home = get(site)
        rec["home_status"] = home.status_code if isinstance(home, requests.Response) else type(home).__name__
        rec["home_final_url"] = home.url if isinstance(home, requests.Response) else None
        rp = robotparser.RobotFileParser(); rr = get(urljoin(site, "/robots.txt")); rtxt = body(rr)
        rp.parse(rtxt.splitlines()) if rtxt else rp.parse([])
        maps = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", rtxt) or [urljoin(site, "/sitemap.xml"), urljoin(site, "/sitemap_index.xml")]
        rec["robots_found"] = bool(rtxt); rec["sitemaps_listed"] = len(maps)
        seen, queue, urls = set(), list(maps), []
        while queue and len(seen) < MAX_SITEMAPS and time.time() - t0 < MAX_MINUTES_PER_SITE * 60:
            sm = queue.pop(0)
            if sm in seen: continue
            seen.add(sm)
            kind, items = parse_sitemap(body(get(sm)))
            if kind == "index":
                vids_first = sorted(items, key=lambda u: 0 if "video" in u.lower() else 1)   # read video sitemaps first
                queue.extend(vids_first)
            else:
                urls.extend(items)
        U = pd.DataFrame(urls, columns=["url", "lastmod", "video_tag"]).drop_duplicates("url") if urls else pd.DataFrame(columns=["url", "lastmod", "video_tag"])
        U["video"] = U.video_tag | U.url.str.contains(VIDEO_URL)
        U["date"] = pd.to_datetime(U.lastmod, errors="coerce", utc=True)
        V = U[U.video]
        rec.update(sitemaps_read=len(seen), sitemap_left_unread=len(queue), urls=len(U), video_urls=len(V),
                   video_tagged=int(U.video_tag.sum()),
                   first_date=str(V.date.min())[:10] if len(V) and V.date.notna().any() else None,
                   last_date=str(V.date.max())[:10] if len(V) and V.date.notna().any() else None)
        if len(V) and V.date.notna().any():
            rec["video_urls_per_year"] = V.dropna(subset=["date"]).groupby(V.date.dt.year).size().to_dict()
        # sample pages spread over time
        pick = V.sort_values("date").iloc[::max(1, len(V) // SAMPLE_PAGES)].head(SAMPLE_PAGES) if len(V) else V
        ok = media_ok = caps = 0; words = []
        for u in pick.url:
            if time.time() - t0 > (MAX_MINUTES_PER_SITE + 4) * 60: break
            if rtxt and not rp.can_fetch(USER_AGENT, u):
                SAMPLES.append(dict(language=lg, url=u, note="disallowed by robots.txt")); continue
            r = get(u); html = body(r)
            f = page_facts(html, u) if html else dict(video_links=[], has_captions=False, text_words=0, published=None, html_lang=None)
            st = None
            if f["video_links"]:
                h = get(f["video_links"][0], method="HEAD")
                st = h.status_code if isinstance(h, requests.Response) else type(h).__name__
                if st == 200 or st == 206: media_ok += 1
            ok += int(bool(html)); caps += int(f["has_captions"]); words.append(f["text_words"])
            SAMPLES.append(dict(language=lg, url=u, page_ok=bool(html), media_status=st, **{k: v for k, v in f.items() if k != "video_links"},
                                media_url=f["video_links"][0] if f["video_links"] else None))
        rec.update(sampled=len(pick), pages_ok=ok, media_reachable=media_ok, with_captions=caps,
                   median_text_words=float(pd.Series(words).median()) if words else None, minutes=round((time.time() - t0) / 60, 1))
        SUMMARY.append(rec)
        print(f"{lg:8s} {host}: home {rec['home_status']}, {rec['urls']:,} URLs in sitemaps, {rec['video_urls']:,} video pages "
              f"({rec.get('first_date')} to {rec.get('last_date')}); sample {ok}/{len(pick)} pages, {media_ok} videos reachable, "
              f"{caps} with captions ({rec['minutes']} min)")

# %% [markdown]
# # SEND THIS BACK

# %%
R = pd.DataFrame(SUMMARY); R.to_csv(OUT / "voa_summary.csv", index=False)
pd.DataFrame(SAMPLES).to_csv(OUT / "voa_sample_pages.csv", index=False)
cols = ["language", "site", "home_status", "urls", "video_urls", "video_tagged", "first_date", "last_date", "sampled", "pages_ok",
        "media_reachable", "with_captions", "median_text_words", "sitemaps_read", "sitemap_left_unread"]
print(R[[c for c in cols if c in R]].to_string(index=False))
for r in SUMMARY:
    if r.get("video_urls_per_year"): print(f"\n{r['language']} video pages per year (sitemap dates):", r["video_urls_per_year"])
print("\nexample sampled pages:")
Sm = pd.DataFrame(SAMPLES)
if len(Sm): print(Sm.groupby("language").head(2)[[c for c in ["language", "url", "published", "media_status", "has_captions", "text_words", "html_lang"] if c in Sm]].to_string(index=False))
print("\nsaved to", OUT)
