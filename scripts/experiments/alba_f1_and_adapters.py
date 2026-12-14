# %% [markdown]
# # ALBA: Figure 1 for greyscale print + which ASR adapters E4 used (CPU only, about 2 min)
#
# 1. Redraws Figure 1 from E1's saved per-year counts (results/e1/t2_by_year.csv): the "gone" segments are hatched and
#    outlined so they read in greyscale, and the % labels sit just above each bar. Nothing is recomputed from the manifest.
#    Writes results/e1/f1_items_per_year.pdf/.png (the old figure is kept as f1_items_per_year_v13.pdf).
# 2. Prints which MMS-1b-all language adapter each service gets (same rule as E4: the first code in the list that the
#    model has). Loads only the tokenizer, no GPU, no audio.
# Send back the SEND THIS BACK cell and the new f1_items_per_year.pdf (download it from Jupyter).

# %%
print("alba_f1_and_adapters version 1 (5 Nov 2026, 01:30)")
from pathlib import Path
ROOT = Path("./alba_data")  # set to your ALBA data folder
E1 = ROOT / "alba" / "results" / "e1"
ASR_MODEL = "facebook/mms-1b-all"
ASR_LANG = {"amh": ["amh"], "bam": ["bam"], "hau": ["hau"], "kin+run": ["kin", "run"], "lin": ["lin"], "orm": ["orm", "gaz", "hae"],
            "sna+nde": ["sna", "nde"], "som": ["som"], "swa": ["swh", "swa"], "tir": ["tir"]}   # copied from E4
import shutil
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LOG = []

# %% [markdown]
# ## 1. Figure 1

# %%
by_year = pd.read_csv(E1 / "t2_by_year.csv", index_col=0)
by_year.index = by_year.index.astype(int)
if (E1 / "f1_items_per_year.pdf").exists() and not (E1 / "f1_items_per_year_v13.pdf").exists():
    shutil.copy(E1 / "f1_items_per_year.pdf", E1 / "f1_items_per_year_v13.pdf")

plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "hatch.linewidth": 0.6})
ARCH, GONE = "#2a78d6", "#eb6834"                       # same colours as v1.3
yrs = by_year.index.values
kept_av = (by_year.kept - by_year.gone).values; gone = by_year.gone.values
fig, ax = plt.subplots(figsize=(3.4, 2.1))
ax.bar(yrs, kept_av, width=0.78, color=ARCH, label="archived")
ax.bar(yrs, gone, width=0.78, bottom=kept_av, color=GONE, hatch="//////", edgecolor="#0b0b0b", linewidth=0.5, label="gone from VOA")
for y, k, g in zip(yrs, by_year.kept.values, gone):
    if g / max(k, 1) >= 0.2:
        ax.text(y, k + 120, f"{100 * g / k:.0f}%", ha="center", va="bottom", fontsize=6.5, color="#0b0b0b")
if yrs.max() == 2025:
    ax.text(2025, by_year.kept.loc[2025] + 120, "Q1", ha="center", va="bottom", fontsize=6.5, color="#52514e")
ax.set_xlim(yrs.min() - 0.7, yrs.max() + 0.7)
ax.set_ylabel("items"); ax.set_xlabel("publication year")
ax.set_xticks([y for y in yrs if y % 2 == 0])
ax.yaxis.grid(True, color="#e6e5e0", linewidth=0.5); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(0, by_year.kept.max() * 1.12)
ax.legend(frameon=False, loc="upper left", fontsize=7, title="% = share of the year gone", title_fontsize=6.5, alignment="left")
fig.tight_layout(pad=0.3)
fig.savefig(E1 / "f1_items_per_year.pdf"); fig.savefig(E1 / "f1_items_per_year.png", dpi=300)
fig.savefig(E1 / "f1_items_per_year_grey.png", dpi=150)   # quick greyscale check below
from PIL import Image
Image.open(E1 / "f1_items_per_year_grey.png").convert("L").save(E1 / "f1_items_per_year_grey.png")
LOG.append(f"Figure 1 redrawn from {len(by_year)} years: {E1 / 'f1_items_per_year.pdf'} (greyscale preview f1_items_per_year_grey.png)")
LOG.append("labelled years: " + ", ".join(f"{y} {100 * g / k:.0f}%" for y, k, g in zip(yrs, by_year.kept, gone) if g / max(k, 1) >= 0.2))

# %% [markdown]
# ## 2. ASR adapters

# %%
try:
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(ASR_MODEL)
    avail = set(proc.tokenizer.vocab.keys())
    LANG = {s: next((c for c in cs if c in avail), None) for s, cs in ASR_LANG.items()}
    LOG.append(f"ASR adapters used: {LANG}")
    LOG.append("codes in the lists that the model also has: " + str({s: [c for c in cs if c in avail] for s, cs in ASR_LANG.items()}))
except Exception as e:
    LOG.append(f"could not load the tokenizer: {type(e).__name__}: {e}")

# %% [markdown]
# # SEND THIS BACK

# %%
print("\n".join(LOG))
