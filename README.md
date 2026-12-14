# ALBA: African-Language Broadcast Archive

ALBA is a preserved, documented copy of the African-language video output of Voice of America (VOA): **62,111 public-domain news videos and programmes, 10,121 hours, from ten VOA services in twelve African languages**, published 2010 to March 2025 and collected in October 2026.

Languages: Amharic, Bambara, Hausa, Kinyarwanda, Kirundi, Lingala, Oromo, Shona, Ndebele, Somali, Swahili, Tigrinya.

- **Data:** University of Southampton research data repository, DOI: [10.5258/SOTON/D4048](https://doi.org/10.5258/SOTON/D4048); files: https://huggingface.co/datasets/Smalls001/ALBA
- **Paper:** *ALBA: Preserving Ten Thousand Hours of African-Language Broadcast News* (under review)

## What is in the release

| Part | Contents |
|---|---|
| `manifest/video_manifest.parquet` | one row per VOA video page (65,106 pages; 64,384 kept): ID, service, URL, date, title, description, VOA page text, duration, file paths, sizes, SHA-1 checksums, availability, date last checked, text language IDs |
| `manifest/spoken_lid.parquet` | spoken-language label per item (MMS-LID-256): top label, probability, second choice, grouped label |
| `media/<service>/` | the files, by service and in folders of up to 1,000 items: `alba_NNNNNN.mp4` (video), `.opus` (16 kHz mono audio of programmes over 5 min) |
| `scripts/` | the code that built ALBA and the baselines in the paper |

Items up to 5 minutes are video only; longer programmes have both a 240p video and an Opus audio file. 2,273 kept items are listed but unavailable: VOA no longer serves them (`availability = gone_from_source`).

## Quick start

```bash
pip install pandas pyarrow numpy        # and ffmpeg for audio
```

```python
from alba_load import ALBA
alba = ALBA("/path/to/alba")
df = alba.manifest(service="hau")            # Hausa items that are available
print(len(df), df.duration_s.sum() / 3600)   # items, hours
x = alba.audio(df.video_id[0], duration_s=30) # first 30 s as 16 kHz float32
alba.verify(service="hau")                    # checksums against the manifest
```

Services: `amh`, `bam`, `hau`, `kin+run`, `lin`, `orm`, `sna+nde`, `som`, `swa`, `tir` (folder names use `_` for `+`).

## Known limitations

- No transcripts: VOA does not publish them for these videos.
- Speech is not always in the service language: English in Studio 7 (`sna+nde`) and Amharic, French in Lingala, code-switching in long programmes, music and jingles.
- Spoken-language labels are automatic. MMS-LID does not separate Kinyarwanda from Kirundi and often labels Tigrinya as Amharic; use the service label there.
- Most clips published in 2013–2014 are gone from VOA and could not be archived; coverage ends 31 March 2025.

## Licence and credit

- **Media and VOA text:** produced by Voice of America and in the public domain. Please credit **Voice of America** as the source. Items crediting news agencies (AP, Reuters, AFP, Getty, EPA) were excluded.
- **ALBA's own files** (manifests, labels, documentation): CC0 1.0, see `LICENSE-DATA.md`.
- **Code:** MIT, see `LICENSE`.

ALBA is not produced, endorsed or supported by Voice of America or the U.S. Agency for Global Media.

## Responsible use

The broadcasts show identifiable people. Do not use ALBA to identify, track or profile individuals (face or speaker recognition, re-identification) or to infer their political, ethnic or religious affiliation.

**Removal requests:** if you appear in an item, or hold rights in footage inside one, write to `aan1n25@soton.ac.uk` and the item will be withdrawn from the next release.

## Reproducing ALBA

`scripts/collection/` rebuilds the manifest from VOA's sitemaps and downloads the files (polite crawl: robots.txt, one request per second per site). `scripts/experiments/` holds the four analyses in the paper (coverage and loss, spoken language, footage reuse, title-to-audio retrieval). Set `ROOT` at the top of each script to your data folder.

## Citation

*To be added after review.*
