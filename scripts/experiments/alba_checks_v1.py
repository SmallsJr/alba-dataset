# %% [markdown]
# # ALBA checks for draft v09 (CPU only, no network, no human annotation; about 10-20 min)
#
# Answers the reviewer points that need numbers from the server. Reads the release manifest, spoken_lid, E3 and E4 outputs.
#   C1  collection flow: found -> kept -> archived (incl. Wayback) -> not archived (gone / failed); labelled; hashed   [A1]
#   C2  Table 3 sizes, one per row (short clips, long Opus, long MP4, thumbnails, manifest, labels); every long item has its MP4?  [A1, A12]
#   C3  items gone from VOA: duration (median, mean, short vs long)                                                    [A39]
#   C4  last months of output per service                                                                               [A39]
#   C5  the 13 Wayback recoveries and the 3 silent items                                                                [A1, A8]
#   C6  Shona/Ndebele: where the other third of the labels goes                                                         [A2]
#   C7  annotation-free LID cross-check: spoken label vs page-title language                                            [A2]
#   C8  footage reuse: publication-date proxy for precision, recall on byte-identical files                             [A3]
#   C9  retrieval: per-service with bootstrap CIs, by length and spoken group, rescore without shared-footage candidates [A4, A41]
#   C10 why English-labelled items retrieve better                                                                      [A42]
#   C11 item IDs all match alba_NNNNNN, so the rename to alba_NNNNNN is a pure prefix swap                           [A45]
# Outputs: alba/results/checks/ (CSV) and the SEND THIS BACK cell.

# %%
print("alba_checks version 1 (2 Nov 2026, 02:30)")
# ===================== CONFIG =====================
from pathlib import Path
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
SPOKEN = ROOT / "release" / "spoken_lid.parquet"
ARCHIVE = ROOT / "video_archive" / "voa"                 # media root (file, video_file, thumb_file are relative to it)
E3 = ROOT / "alba" / "results" / "e3"                    # strict run (Hamming 4) here, default run (Hamming 6) in dist6_default/
E3_DEFAULT = E3 / "dist6_default"
E4 = ROOT / "alba" / "results" / "e4"
OUT = ROOT / "alba" / "results" / "checks"
LONG_OVER_S = 300
DATE_WINDOW_DAYS = 7
N_BOOT = 1000
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import re, unicodedata
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
LOG = []                                                  # everything printed in SEND THIS BACK
def say(*a): LOG.append(" ".join(str(x) for x in a))
def table(title, df): LOG.append(f"\n=== {title} ===\n" + df.to_string())

M = pd.read_parquet(MANIFEST)
for c in ["service", "availability", "kind"]: M[c] = M[c].astype(str)
M["published"] = pd.to_datetime(M.published, errors="coerce", utc=True)
M["h"] = M.duration_s.fillna(0) / 3600
M["long"] = M.duration_s.fillna(0) > LONG_OVER_S
M["archived"] = M.availability.isin(["archived", "recovered_wayback"])
K = M[M.keep].copy()
A = K[K.archived].copy()
I = pd.read_parquet(SPOKEN)
I["service"] = I.service.astype(str)
SERVICE_LANG = {"amh": {"amh"}, "bam": {"bam"}, "hau": {"hau"}, "kin+run": {"kin", "run"}, "lin": {"lin"}, "orm": {"orm", "gaz", "hae", "gax"},
                "sna+nde": {"sna", "nde"}, "som": {"som"}, "swa": {"swh", "swa", "swc"}, "tir": {"tir"}}
print(f"manifest {len(M):,} rows; spoken_lid {len(I):,} rows")

# %% [markdown]
# ## C1 collection flow

# %%
gone = K.availability.eq("gone_from_source"); failed = ~K.archived & ~gone
flow = pd.DataFrame([
    ("pages found", len(M), M.h.sum()),
    ("  excluded (all reasons)", int((~M.keep).sum()), M.h[~M.keep].sum()),
    ("kept", len(K), K.h.sum()),
    ("  archived", len(A), A.h.sum()),
    ("    of which recovered from Wayback", int(A.availability.eq("recovered_wayback").sum()), A.h[A.availability.eq("recovered_wayback")].sum()),
    ("  not archived", int((~K.archived).sum()), K.h[~K.archived].sum()),
    ("    gone from VOA (404/403/410)", int(gone.sum()), K.h[gone].sum()),
    ("    failed for other reasons", int(failed.sum()), K.h[failed].sum()),
    ("archived short clips (<= 5 min)", int((~A.long).sum()), A.h[~A.long].sum()),
    ("archived long programmes (> 5 min)", int(A.long.sum()), A.h[A.long].sum()),
    ("  long with Opus audio", int((A.long & A.kind.eq("audio+video")).sum()), np.nan),
    ("  long with MP4 video", int((A.long & A.video_file.notna()).sum()) if "video_file" in A else 0, np.nan),
    ("archived items with no audio track", int(A.kind.eq("video_no_audio").sum()), A.h[A.kind.eq("video_no_audio")].sum()),
    ("spoken-language labels", int(I.video_id.isin(A.video_id).sum()), np.nan),
], columns=["step", "items", "hours"]).set_index("step")
flow["hours"] = flow.hours.round(1)
excl = M[~M.keep].groupby("exclude_reason").size() if "exclude_reason" in M else pd.Series(dtype=int)
unlabelled = sorted(set(A.video_id) - set(I.video_id))
# clips that went into footage hashing
hashed = set()
for f in (E3 / "hashes").glob("*/part_*.parquet"): hashed |= set(pd.read_parquet(f, columns=["video_id"]).video_id)
short_arch = A[~A.long & A.kind.isin(["video", "video_no_audio"])]
not_hashed = short_arch[~short_arch.video_id.isin(hashed)]
flow.to_csv(OUT / "c1_flow.csv")
table("C1 collection flow", flow)
say("excluded by reason:", excl.to_dict())
say(f"archived but no spoken label: {len(unlabelled)}", unlabelled[:10], "| their kinds:", A[A.video_id.isin(unlabelled)].kind.value_counts().to_dict())
say(f"short clips archived as video: {len(short_arch):,}; with frame hashes: {short_arch.video_id.isin(hashed).sum():,}; without: {len(not_hashed):,}")
say("  unhashed clips, duration (s) quantiles:", not_hashed.duration_s.quantile([0, .5, .9, 1]).round(1).to_dict(),
    "| hash errors logged:", sum(len(pd.read_csv(f)) for f in (E3 / "hashes").glob("*/errors.csv")))
say("  archived short-clip kinds:", A[~A.long].kind.value_counts().to_dict(), "| archived long kinds:", A[A.long].kind.value_counts().to_dict())

# %% [markdown]
# ## C2 Table 3 sizes, one per row

# %%
def gb(s): return round(pd.to_numeric(s, errors="coerce").fillna(0).sum() / 1e9, 1)
short_v = A[~A.long]
long_opus = A[A.long & A.kind.eq("audio+video")]
long_mp4 = A[A.long & A.video_file.notna()] if "video_file" in A else A.iloc[:0]
thumbs = A.thumb_file.dropna() if "thumb_file" in A else pd.Series(dtype=str)
thumb_bytes = sum((ARCHIVE / t).stat().st_size for t in thumbs if (ARCHIVE / t).exists())
missing_mp4 = A[A.long & (A.video_file.isna() if "video_file" in A else True)]
missing_on_disk = [v for v, f in zip(long_mp4.video_id, long_mp4.video_file) if not (ARCHIVE / f).exists()]
t3 = pd.DataFrame([
    ("short clips, MP4", len(short_v), gb(short_v.bytes)),
    ("long programmes, Opus", len(long_opus), gb(long_opus.bytes)),
    ("long programmes, MP4", len(long_mp4), gb(long_mp4.video_bytes)),
    ("thumbnails, JPEG", len(thumbs), round(thumb_bytes / 1e9, 1)),
    ("manifest (parquet)", len(M), round(MANIFEST.stat().st_size / 1e9, 3)),
    ("spoken-language labels (parquet)", len(I), round(SPOKEN.stat().st_size / 1e9, 3)),
], columns=["part", "items", "GB"]).set_index("part")
t3.loc["total"] = [np.nan, t3.GB.sum().round(1)]
t3.to_csv(OUT / "c2_table3_sizes.csv")
table("C2 Table 3 sizes", t3)
say(f"long programmes archived: {int(A.long.sum()):,}; without an MP4 in the manifest: {len(missing_mp4)}", missing_mp4.video_id.tolist()[:10],
    "kinds:", missing_mp4.kind.value_counts().to_dict(), f"| MP4 listed but missing on disk: {len(missing_on_disk)}", missing_on_disk[:10])

# %% [markdown]
# ## C3-C5 lost items, last months, Wayback and silent items

# %%
G = K[gone]
c3 = pd.DataFrame({"items": [len(G)], "hours": [round(G.h.sum(), 1)], "median_s": [G.duration_s.median()], "mean_s": [round(G.duration_s.mean(), 1)],
                   "short_share_pct": [round(100 * (~G.long).mean(), 1)], "max_s": [G.duration_s.max()]})
table("C3 items gone from VOA", c3)
say("  by publication year:", G.published.dt.year.value_counts().sort_index().to_dict())
say("  duration quantiles (s):", G.duration_s.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())

K["month"] = K.published.dt.strftime("%Y-%m")
c4 = K[K.published >= "2024-10-01"].pivot_table(index="month", columns="service", values="video_id", aggfunc="size", fill_value=0)
c4["all"] = c4.sum(1)
table("C4 items per month from Oct 2024", c4)
say("last item per service:", K.groupby("service").published.max().dt.strftime("%Y-%m-%d").to_dict())

cols = [c for c in ["video_id", "service", "published", "duration_s", "kind", "title"] if c in A]
W = A[A.availability.eq("recovered_wayback")][cols].copy(); W["title"] = W.title.str[:50]; W["published"] = W.published.dt.date
table(f"C5 recovered from the Wayback Machine ({len(W)}; all inside the archived total)", W.set_index("video_id"))
S3 = A[A.kind.eq("video_no_audio")][cols].copy(); S3["title"] = S3.title.str[:50]; S3["published"] = S3.published.dt.date
table("C5 archived items with no audio track", S3.set_index("video_id"))

# %% [markdown]
# ## C6-C7 spoken language: Shona/Ndebele and title-language agreement

# %%
J = I.merge(A[["video_id", "long", "lid_title"] if "lid_title" in A else ["video_id", "long"]], on="video_id", how="left")
J["length"] = np.where(J.long, "long", "short")
sn = J[J.service == "sna+nde"]
c6 = pd.crosstab(sn.spoken_group, sn.length, margins=True)
c6["pct_of_all"] = (100 * c6["All"] / len(sn)).round(1)
table("C6 Shona/Ndebele spoken groups (items)", c6.sort_values("All", ascending=False))
say("  raw labels outside service language/English:", sn[~sn.spoken_group.isin(["service language", "English"])].spoken_lang.value_counts().head(12).to_dict())
say("  page-title language:", sn.lid_title.value_counts().head(6).to_dict() if "lid_title" in sn else "n/a")
if "lid_w2" in sn:
    L2 = sn[sn.long & sn.lid_w2.notna()]
    say(f"  long programmes: {len(L2):,}; window 1 / window 2 language pairs (top):", L2.groupby(["spoken_lang", "lid_w2"]).size().sort_values(ascending=False).head(8).to_dict())

O = J[J.spoken_group == "other (likely non-speech)"]
say(f"\n'other (likely non-speech)': {len(O):,} items ({100 * len(O) / len(J):.1f}%); short/long:", O.length.value_counts().to_dict(),
    "| top-label p median:", round(O.p.median(), 3), "vs all:", round(J.p.median(), 3), "| share with p < 0.5:", f"{(O.p < 0.5).mean():.0%}")

if "lid_title" in J:
    J["title_group"] = [("service language" if str(t) in SERVICE_LANG[s] else "English" if str(t) == "eng" else "other/unknown")
                        for t, s in zip(J.lid_title, J.service)]
    J["spoken_svc"] = J.spoken_group.isin(["service language", "close relative"])
    c7 = J.groupby(["service", "title_group"]).agg(items=("video_id", "size"), spoken_service_lang_pct=("spoken_svc", lambda s: round(100 * s.mean(), 1)),
                                                    spoken_english_pct=("spoken_group", lambda s: round(100 * (s == "English").mean(), 1))).unstack("title_group")
    c7.to_csv(OUT / "c7_title_vs_spoken.csv")
    table("C7 spoken label by page-title language (rows: service; % of items whose spoken label is service language incl. relatives / English)", c7)
    tot = J.groupby("title_group").agg(items=("video_id", "size"), spoken_service_lang_pct=("spoken_svc", lambda s: round(100 * s.mean(), 1)),
                                       spoken_english_pct=("spoken_group", lambda s: round(100 * (s == "English").mean(), 1)))
    table("C7 all services", tot)
    tir = J[(J.service == "tir") & (J.title_group == "service language")]
    say(f"Tigrinya items with a Tigrinya title: {len(tir):,}; spoken label Amharic: {100 * (tir.spoken_lang == 'amh').mean():.1f}%")

# %% [markdown]
# ## C8 footage reuse: date proxy for precision, recall on byte-identical files

# %%
pub = M.set_index("video_id").published
svc_items = {s: g.video_id.values for s, g in A[A.video_id.isin(hashed)].groupby("service")}
def date_proxy(P, label):
    P = P.copy()
    def days(x, y): return (pd.Series(pub.reindex(x).values) - pd.Series(pub.reindex(y).values)).dt.total_seconds().abs().values / 86400
    P["gap"] = days(P.a, P.b)
    ra = np.array([rng.choice(svc_items[s]) for s in P.sa]); rb = np.array([rng.choice(svc_items[s]) for s in P.sb])
    rgap = days(ra, rb)
    rows = []
    for name, m in [("cross-service", P.cross.values), ("within service", ~P.cross.values)]:
        if m.sum() == 0: continue
        rows.append(dict(run=label, pairs=name, n=int(m.sum()), within_7d_pct=round(100 * np.mean(P.gap.values[m] <= DATE_WINDOW_DAYS), 1),
                         random_within_7d_pct=round(100 * np.mean(rgap[m] <= DATE_WINDOW_DAYS), 1), median_gap_days=round(float(np.nanmedian(P.gap.values[m])), 1),
                         over_365d_pct=round(100 * np.mean(P.gap.values[m] > 365), 1)))
    return rows, P

runs = {"Hamming 6 (default)": E3_DEFAULT / "clip_pairs.parquet", "Hamming 4 (strict)": E3 / "clip_pairs.parquet"}
c8, PAIRS = [], {}
for label, f in runs.items():
    if f.exists():
        r, PAIRS[label] = date_proxy(pd.read_parquet(f), label); c8 += r
c8 = pd.DataFrame(c8); c8.to_csv(OUT / "c8_date_proxy.csv", index=False)
table(f"C8 matched pairs published within {DATE_WINDOW_DAYS} days of each other, vs random pairs from the same services", c8)

sha = A[A.video_id.isin(hashed) & A.sha1.notna()][["video_id", "sha1", "service"]]
dup = sha[sha.duplicated("sha1", keep=False)]
ident = set()
for _, g in dup.groupby("sha1"):
    v = sorted(g.video_id)
    ident |= {(v[i], v[j]) for i in range(len(v)) for j in range(i + 1, len(v))}
for label, P in PAIRS.items():
    found = {tuple(sorted(x)) for x in zip(P.a, P.b)}
    hit = len(ident & found)
    say(f"C8 recall on byte-identical clip pairs, {label}: {hit:,}/{len(ident):,} = {100 * hit / max(1, len(ident)):.1f}% "
        f"(identical pairs that are cross-service: {sum(sha.set_index('video_id').service[a] != sha.set_index('video_id').service[b] for a, b in ident):,})")
if PAIRS:
    P6 = next(iter(PAIRS.values()))
    far = P6[P6.cross & (P6.gap > 365)].head(6).merge(M[["video_id", "title"]].rename(columns={"video_id": "a", "title": "ta"}), on="a").merge(
        M[["video_id", "title"]].rename(columns={"video_id": "b", "title": "tb"}), on="b")
    say("cross-service pairs more than a year apart (to eyeball: archive footage or false match?):")
    for r in far.itertuples(): say(f"  {r.a} [{r.sa}] {str(r.ta)[:45]} | {r.b} [{r.sb}] {str(r.tb)[:45]} | {r.gap:.0f} days")

# %% [markdown]
# ## C9-C10 retrieval: CIs, breakdowns, rescore without shared-footage candidates, English-labelled items

# %%
from sklearn.feature_extraction.text import CountVectorizer
R = pd.read_parquet(E4 / "e4_ranks.parquet")
R["rr"] = np.where(R["rank"] <= 10, 1 / R["rank"], 0.0)
R = R.merge(A[["video_id", "duration_s", "long"] + (["length_bin"] if "length_bin" in A else [])], on="video_id", how="left")
def boot(x):
    x = np.asarray(x); b = rng.choice(x, (N_BOOT, len(x))).mean(1)
    return f"{x.mean():.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]"
c9 = R.pivot_table(index="service", columns="model", values="rr", aggfunc=boot)
tr = pd.concat([pd.read_parquet(f) for f in (E4 / "transcripts").glob("*.parquet")])
tr = tr.merge(A[["video_id", "service"]], on="video_id")
c9["n"] = R[R.model == "BM25 char 3-5"].groupby("service").size()
c9["empty_transcript_pct"] = tr.groupby("service").transcript.apply(lambda s: round(100 * (s.fillna("").str.strip().str.len() < 5).mean(), 1))
c9.to_csv(OUT / "c9_per_service_ci.csv")
table(f"C9 MRR@10 per service with 95% bootstrap CI ({N_BOOT} resamples)", c9)
bins = "length_bin" if "length_bin" in R else "long"
table(f"C9 MRR@10 by {bins}", R.pivot_table(index=bins, columns="model", values="rr", aggfunc="mean").round(3).join(
    R[R.model == "BM25 char 3-5"].groupby(bins).size().rename("n")))
table("C9 MRR@10 by spoken-language group", R.pivot_table(index="spoken_group", columns="model", values="rr", aggfunc="mean").round(3).join(
    R[R.model == "BM25 char 3-5"].groupby("spoken_group").size().rename("n")))

# rescore BM25 with candidates that share footage with the query removed (E3 default pairs, within service)
def bm25(queries, docs, analyzer, ngram, k1=1.2, b=0.75):
    cv = CountVectorizer(analyzer=analyzer, ngram_range=ngram, token_pattern=r"(?u)\b\w+\b", lowercase=True, min_df=1)
    X = cv.fit_transform(docs).tocsr().astype(np.float32)
    N = X.shape[0]; df = np.asarray((X > 0).sum(0)).ravel()
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(1)).ravel(); avg = dl.mean() if dl.mean() > 0 else 1.0
    X = X.tocoo(); denom = X.data + k1 * (1 - b + b * dl[X.row] / avg)
    Wm = X.copy(); Wm.data = (X.data * (k1 + 1) / denom) * idf[X.col]
    Q = (cv.transform(queries) > 0).astype(np.float32)
    return (Q @ Wm.tocsr().T).toarray()
def ranks(S):
    gold = np.diag(S).copy()
    return (S > gold[:, None]).sum(1) + 1 + 0.5 * ((S == gold[:, None]).sum(1) - 1)
def norm(s): return unicodedata.normalize("NFC", str(s)).lower()
nbr = {}
if PAIRS:
    P6 = next(iter(PAIRS.values()))
    for a, b in zip(P6.a, P6.b): nbr.setdefault(a, set()).add(b); nbr.setdefault(b, set()).add(a)
D = tr.merge(A[["video_id", "title"]], on="video_id")
D = D[D.video_id.isin(R.video_id)]
rows = []
for svc, g in D.groupby("service"):
    g = g.reset_index(drop=True); idx = {v: i for i, v in enumerate(g.video_id)}
    q = [norm(t) for t in g.title]; d = [norm(t) for t in g.transcript.fillna("")]
    mask = np.zeros((len(g), len(g)), bool)
    for i, v in enumerate(g.video_id):
        for u in nbr.get(v, ()):
            if u in idx and idx[u] != i: mask[i, idx[u]] = True
    for name, an, ng in [("BM25 char 3-5", "char_wb", (3, 5)), ("BM25 words", "word", (1, 1))]:
        S = bm25(q, d, an, ng); r0 = ranks(S); S[mask] = -np.inf; r1 = ranks(S)
        rows.append(dict(service=svc, model=name, n=len(g), queries_with_shared_footage=int(mask.any(1).sum()),
                         MRR10=np.mean(np.where(r0 <= 10, 1 / r0, 0)), MRR10_no_shared=np.mean(np.where(r1 <= 10, 1 / r1, 0)),
                         R10=np.mean(r0 <= 10), R10_no_shared=np.mean(r1 <= 10)))
c9b = pd.DataFrame(rows)
c9b.to_csv(OUT / "c9_rescore_no_shared_footage.csv", index=False)
mean_b = c9b.groupby("model")[["queries_with_shared_footage", "MRR10", "MRR10_no_shared", "R10", "R10_no_shared"]].mean().round(3)
table("C9 rescore without candidates that share footage with the query (mean over services)", mean_b)
table("C9 rescore per service, BM25 char 3-5", c9b[c9b.model == "BM25 char 3-5"].set_index("service").round(3))

E = R[R.model == "BM25 char 3-5"].copy()
if "lid_title" in E:
    E["title_group"] = [("service language" if str(t) in SERVICE_LANG[s] else "English" if str(t) == "eng" else "other/unknown")
                        for t, s in zip(E.lid_title, E.service)]
c10 = E[E.spoken_group.isin(["English", "service language"])].pivot_table(index="service", columns="spoken_group", values="rr",
                                                                           aggfunc=["mean", "size"]).round(3)
table("C10 BM25 char MRR@10 and n by service, English-labelled vs service-language items", c10)
if "title_group" in E:
    table("C10 English-labelled items by title language", E[E.spoken_group == "English"].groupby("title_group").agg(n=("rr", "size"), MRR10=("rr", "mean")).round(3))
    table("C10 service-language items by title language", E[E.spoken_group == "service language"].groupby("title_group").agg(n=("rr", "size"), MRR10=("rr", "mean")).round(3))
say("English-labelled items, short/long:", E[E.spoken_group == "English"].long.map({True: "long", False: "short"}).value_counts().to_dict(),
    "| service-language items:", E[E.spoken_group == "service language"].long.map({True: "long", False: "short"}).value_counts().to_dict())

# %% [markdown]
# ## C11 item IDs

# %%
ok = M.video_id.astype(str).str.fullmatch(r"alba_\d{6}")
say(f"\nC11 IDs matching alba_NNNNNN: {ok.sum():,}/{len(M):,}; not matching:", M.video_id[~ok].head(5).tolist(),
    "| files whose name is not the ID:", int(sum(Path(str(f)).stem != v for v, f in zip(A.video_id, A.file) if isinstance(f, str))))

# %% [markdown]
# # SEND THIS BACK

# %%
print("\n".join(LOG))
print("\nsaved to", OUT)
