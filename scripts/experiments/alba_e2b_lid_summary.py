# %% [markdown]
# # ALBA E2b: grouped spoken-language summary and the Tigrinya/Amharic check (no GPU; reads release/spoken_lid.parquet)
#
# Groups MMS-LID labels the way the paper reports them:
#   - service language, strict (the service's own ISO code(s))
#   - service language incl. close relatives (Bambara: Dyula, Maninka; Shona/Ndebele: Zulu as an Ndebele proxy)
#   - English, French, Arabic, another of our languages, mixed (long programmes whose two windows disagree), silence,
#     and "other" (labels with no plausible source here, e.g. Nynorsk, Waray, Breton: most likely music, jingles or noise)
# Then looks at the Tigrinya items labelled Amharic: how confident the model was, its second choice, page-title language.
# Writes release/spoken_lid.parquet back with a spoken_group column.

# %%
print("alba_e2b_lid_summary version 1 (28 Oct 2026, 08:15)")
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
ROOT = Path("./alba_data")  # set to your ALBA data folder
I = pd.read_parquet(ROOT / "release" / "spoken_lid.parquet")
M = pd.read_parquet(ROOT / "release" / "video_manifest.parquet").reindex(columns=["video_id", "title", "lid_title"])
OUT = ROOT / "alba" / "results" / "e2"; OUT.mkdir(parents=True, exist_ok=True)

STRICT = {"amh": {"amh"}, "bam": {"bam"}, "hau": {"hau"}, "kin+run": {"kin", "run"}, "lin": {"lin"}, "orm": {"orm", "gaz", "hae", "gax"},
          "sna+nde": {"sna", "nde"}, "som": {"som"}, "swa": {"swh", "swa", "swc"}, "tir": {"tir"}}
RELATIVES = {"bam": {"dyu", "emk", "mnk", "mku"}, "sna+nde": {"zul", "xho"}}
OURS = set().union(*STRICT.values())
# languages that plausibly occur in VOA Africa broadcasts besides the service languages (kept as themselves, not "other")
PLAUSIBLE = {"eng", "fra", "arb", "ara", "por", "zul", "xho", "nya", "lug", "luo", "kik", "yor", "ibo", "ful", "fuv", "wol", "sag",
             "kon", "lua", "nso", "tsn", "sot", "afr", "ewe", "aka", "twi", "mlg", "dyu", "emk"}

def group(lab, svc):
    if lab in ("mixed", "silence"): return lab
    if lab in STRICT[svc]: return "service language"
    if lab in RELATIVES.get(svc, set()): return "close relative"
    if lab == "eng": return "English"
    if lab == "fra": return "French"
    if lab in ("arb", "ara"): return "Arabic"
    if lab in OURS: return "another ALBA language"
    if lab in PLAUSIBLE: return "other African/regional"
    return "other (likely non-speech)"
I["spoken_group"] = [group(l, s) for l, s in zip(I.spoken_lang.fillna("silence"), I.service)]
I.to_parquet(ROOT / "release" / "spoken_lid.parquet", index=False)

order = ["service language", "close relative", "English", "French", "Arabic", "another ALBA language", "other African/regional",
         "mixed", "silence", "other (likely non-speech)"]
T = pd.crosstab(I.service, I.spoken_group, normalize="index").mul(100).round(1).reindex(columns=order, fill_value=0)
T["service lang. incl. relatives"] = T["service language"] + T["close relative"]
tot = I.spoken_group.value_counts(normalize=True).mul(100).round(1).reindex(order, fill_value=0)
T.loc["total"] = list(tot.values) + [round(tot["service language"] + tot["close relative"], 1)]
T.to_csv(OUT / "e2_grouped_by_service.csv")

# what the "other (likely non-speech)" labels are, and how sure the model was
O = I[I.spoken_group == "other (likely non-speech)"]

# Tigrinya items labelled Amharic
TA = I[(I.service == "tir") & (I.spoken_lang == "amh")].merge(M, on="video_id", how="left", suffixes=("", "_m"))
TT = I[(I.service == "tir") & (I.spoken_lang == "tir")].merge(M, on="video_id", how="left", suffixes=("", "_m"))

# %% [markdown]
# # SEND THIS BACK

# %%
print("=== % of items per service, grouped ===")
print(T.to_string())
print(f"\n'other (likely non-speech)': {len(O):,} items; top labels:", O.spoken_lang.value_counts().head(8).to_dict())
print("  their top-label probability (median, 25%):", round(O.p.median(), 3), round(O.p.quantile(.25), 3),
      "| all items:", round(I.p.median(), 3), round(I.p.quantile(.25), 3))
print(f"\n=== Tigrinya items labelled Amharic: {len(TA):,} ===")
print("model confidence, median / 25%:", round(TA.p.median(), 3), round(TA.p.quantile(.25), 3),
      "| Tigrinya items labelled Tigrinya:", round(TT.p.median(), 3), round(TT.p.quantile(.25), 3))
print("share with p >= 0.9:", f"{(TA.p >= 0.9).mean():.0%}", "| second choice:", TA.lid2.value_counts().head(4).to_dict())
print("page-title language of those items:", TA.lid_title.value_counts().head(4).to_dict())
print("by length:", pd.cut(TA.duration_s, [0, 60, 300, 1800, 1e9], labels=["<1m", "1-5m", "5-30m", ">30m"]).value_counts().sort_index().to_dict(),
      "| all Tigrinya items:", pd.cut(I[I.service == "tir"].duration_s, [0, 60, 300, 1800, 1e9], labels=["<1m", "1-5m", "5-30m", ">30m"]).value_counts().sort_index().to_dict())
print("example titles:"); print(TA.title.dropna().sample(min(8, TA.title.notna().sum()), random_state=0).str[:90].to_string(index=False))
print("\nsaved:", OUT / "e2_grouped_by_service.csv", "and spoken_group in release/spoken_lid.parquet")
