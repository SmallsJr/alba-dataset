# %% [markdown]
# # ALBA E1: coverage and loss (no network, no GPU; reads the release manifest only)
#
# Produces the paper's archive table and the evidence for the preservation argument:
#   T1  per service: languages, kept items and hours, archived items and hours, what form they are kept in, items/hours gone, years, size
#   T2  per service x publication year: kept items, gone items, share gone
#   T3  loss by length (short clips vs long programmes)
#   T4  when each service's output stops (last month with an item; monthly counts from Jan 2024)
#   T5  items published before 2 July 2013 (Smith-Mundt: VOA does not distribute these inside the US; one sentence in the datasheet)
#   F1  figure: items per publication year, archived vs gone (v1.2: one axis, sized for one paper column; services are in T1)
# Outputs go to results/e1/ as CSV, a LaTeX table (booktabs) for T1, and a PDF/PNG figure.

# %%
print("alba_e1_coverage_loss version 1.3 (28 Oct 2026, 10:00)")   # v1.3: 2025 bar labelled "Q1" (the "Jan–Mar" label overlapped)   # v1.1: items recovered from the Wayback Machine count as archived and are shown separately
# ===================== CONFIG =====================
from pathlib import Path
ROOT = Path("./alba_data")  # set to your ALBA data folder
MANIFEST = ROOT / "release" / "video_manifest.parquet"
OUT = ROOT / "alba" / "results" / "e1"
SMITH_MUNDT = "2013-07-02"
LONG_OVER_S = 300
# ===================================================
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"amh": "Amharic", "bam": "Bambara", "hau": "Hausa", "kin+run": "Kinyarwanda, Kirundi", "lin": "Lingala", "orm": "Oromo",
         "sna+nde": "Shona, Ndebele", "som": "Somali", "swa": "Swahili", "tir": "Tigrinya"}

M = pd.read_parquet(MANIFEST)
M["service"] = M.service.astype(str)
M["published"] = pd.to_datetime(M.published, errors="coerce", utc=True)
M["year"] = M.published.dt.year.astype("Int64")
M["h"] = M.duration_s.fillna(0) / 3600
M["long"] = M.duration_s.fillna(0) > LONG_OVER_S
M["archived"] = M.availability.astype(str).isin(["archived", "recovered_wayback"])
M["recovered"] = M.availability.astype(str).eq("recovered_wayback")
M["gone"] = M.availability.astype(str).eq("gone_from_source")
M["form"] = M.kind.astype(str).replace({"audio+video": "video+audio", "audio_only": "audio only", "video": "video",
                                        "video_no_audio": "video, no audio", "nan": "not archived", "None": "not archived"})
M["GB"] = (M.bytes.fillna(0) + M.get("video_bytes", pd.Series(0, index=M.index)).fillna(0)) / 1e9
K = M[M.keep].copy()
print(f"{len(M):,} pages; kept {len(K):,} ({K.h.sum():,.0f} h); archived {int(K.archived.sum()):,} (of which {int(K.recovered.sum())} recovered from the Wayback Machine); gone {int(K.gone.sum()):,}; "
      f"other failures {int((~K.archived & ~K.gone).sum()):,}; publication date missing for {int(K.year.isna().sum()):,} kept items")

# %% [markdown]
# ## T1: the archive table

# %%
def t1_row(g, name):
    return pd.Series(dict(
        languages=NAMES.get(name, name), kept=len(g), kept_h=g.h.sum(), archived=int(g.archived.sum()), archived_h=g.h[g.archived].sum(),
        video=int((g.form == "video").sum()), video_audio=int((g.form == "video+audio").sum()), audio_only=int((g.form == "audio only").sum()),
        no_audio=int((g.form == "video, no audio").sum()), recovered=int(g.recovered.sum()), gone=int(g.gone.sum()), gone_h=g.h[g.gone].sum(),
        gone_pct=100 * g.gone.mean(), first=g.year.min(), last=g.year.max(), GB=g.GB.sum()))
T1 = pd.DataFrame({s: t1_row(g, s) for s, g in K.groupby("service")}).T   # no groupby-apply (drops the grouping column)
T1.loc["total"] = t1_row(K, "Total")
T1.to_csv(OUT / "t1_archive_by_service.csv")

def fmt(x, d=0): return f"{x:,.{d}f}"
lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Service & Language(s) & Items & Hours & Archived (\%) & Gone & Years & GB \\", r"\midrule"]
for s, r in T1.iterrows():
    if s == "total": lines.append(r"\midrule")
    yrs = f"{int(r['first'])}--{int(r['last'])}" if pd.notna(r["first"]) else "--"
    lines.append(f"{'' if s == 'total' else s} & {r.languages} & {fmt(r.kept)} & {fmt(r.kept_h)} & "
                 f"{100 * r.archived / r.kept:.1f} & {fmt(r.gone)} & {yrs} & {fmt(r.GB)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "t1_archive_by_service.tex").write_text("\n".join(lines))

# %% [markdown]
# ## T2-T5

# %%
T2 = K.dropna(subset=["year"]).pivot_table(index="service", columns="year", values="video_id", aggfunc="size", fill_value=0)
G2 = K[K.gone].dropna(subset=["year"]).pivot_table(index="service", columns="year", values="video_id", aggfunc="size", fill_value=0) \
       .reindex(index=T2.index, columns=T2.columns, fill_value=0)
by_year = pd.DataFrame({"kept": K.groupby("year").size(), "gone": K[K.gone].groupby("year").size()}).fillna(0).astype(int)
by_year["gone_pct"] = (100 * by_year.gone / by_year.kept).round(1)
T2.to_csv(OUT / "t2_kept_by_service_year.csv"); G2.to_csv(OUT / "t2_gone_by_service_year.csv"); by_year.to_csv(OUT / "t2_by_year.csv")

K["length"] = np.where(K.long, f"> {LONG_OVER_S // 60} min", f"<= {LONG_OVER_S // 60} min")
T3 = K.groupby("length").agg(kept=("video_id", "size"), kept_h=("h", "sum"), gone=("gone", "sum"), gone_h=("h", lambda s: s[K.loc[s.index, "gone"]].sum()))
T3["gone_pct"] = (100 * T3.gone / T3.kept).round(2)
lb = K.groupby("length_bin").agg(kept=("video_id", "size"), gone=("gone", "sum")); lb["gone_pct"] = (100 * lb.gone / lb.kept).round(2)
T3.to_csv(OUT / "t3_loss_by_length.csv"); lb.to_csv(OUT / "t3_loss_by_length_bin.csv")

K["month"] = K.published.dt.strftime("%Y-%m")
T4 = pd.DataFrame({"last_item": K.groupby("service").published.max().dt.strftime("%Y-%m-%d"),
                   "items_2024": K[K.year == 2024].groupby("service").size(), "items_2025": K[K.year == 2025].groupby("service").size()}).fillna(0)
T4["2025_vs_2024"] = (T4.items_2025 / T4.items_2024.replace(0, np.nan)).round(2)
monthly = K[K.published >= "2024-01-01"].pivot_table(index="month", columns="service", values="video_id", aggfunc="size", fill_value=0)
T4.to_csv(OUT / "t4_output_stop.csv"); monthly.to_csv(OUT / "t4_monthly_from_2024.csv")

pre = K.published < pd.Timestamp(SMITH_MUNDT, tz="UTC")
T5 = pd.DataFrame({"items_before": K[pre].groupby("service").size(), "hours_before": K[pre].groupby("service").h.sum().round(1)}).fillna(0)
T5.loc["total"] = T5.sum()
T5.to_csv(OUT / "t5_before_july_2013.csv")

# %% [markdown]
# ## F1: items per publication year, split into archived and gone (one axis; services are in T1)

# %%
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
ARCH, GONE = "#2a78d6", "#eb6834"                       # validated pair (CVD dE 24.7)
yrs = by_year.index.astype(int).values
kept_av = (by_year.kept - by_year.gone).values; gone = by_year.gone.values
fig, ax = plt.subplots(figsize=(3.4, 2.1))             # one column of an ACM/IEEE two-column page
ax.bar(yrs, kept_av, width=0.78, color=ARCH, label="archived")
ax.bar(yrs, gone, width=0.78, bottom=kept_av, color=GONE, label="gone from VOA", edgecolor="#fcfcfb", linewidth=0.6)
for y, k, g in zip(yrs, by_year.kept.values, gone):
    if g / max(k, 1) >= 0.2: ax.text(y, k + 150, f"{100 * g / k:.0f}%", ha="center", va="bottom", fontsize=6.5, color="#0b0b0b")
last = yrs.max()
if last == 2025: ax.text(last, by_year.kept.iloc[-1] + 150, "Q1", ha="center", va="bottom", fontsize=6.5, color="#52514e")
ax.set_xlim(yrs.min() - 0.7, yrs.max() + 0.7)
ax.set_ylabel("items"); ax.set_xlabel("publication year")
ax.set_xticks([y for y in yrs if y % 2 == 0])
ax.yaxis.grid(True, color="#e6e5e0", linewidth=0.5); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(0, by_year.kept.max() * 1.12)
ax.legend(frameon=False, loc="upper left", fontsize=7, title="% = share of the year gone", title_fontsize=6.5, alignment="left")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "f1_items_per_year.pdf"); fig.savefig(OUT / "f1_items_per_year.png", dpi=300)

# %% [markdown]
# # SEND THIS BACK

# %%
show = T1.copy()
for c in ["kept_h", "archived_h", "gone_h", "GB"]: show[c] = show[c].astype(float).round(1)
show["gone_pct"] = show.gone_pct.astype(float).round(2)
print("=== T1 archive by service ===")
print(show.to_string())
print("\n=== T2 kept and gone by publication year (all services) ===")
print(by_year.T.to_string())
print("\ngone by service and year (only cells > 0):")
print(G2.loc[:, (G2 > 0).any()].to_string())
print("\n=== T3 loss by length ===")
print(T3.round(1).to_string()); print(lb.to_string())
print("\n=== T4 when output stops ===")
print(T4.to_string())
print("\nmonthly items from Jan 2024 (all services):", K[K.published >= "2024-01-01"].groupby("month").size().to_dict())
print(f"\n=== T5 items published before {SMITH_MUNDT} ===")
print(T5.to_string())
print("\nexcluded pages by service:", M[~M.keep].groupby(["service", "exclude_reason"]).size().unstack(fill_value=0).to_dict("index"))
print("\nsaved to", OUT)
