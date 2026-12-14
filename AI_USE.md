# Use of generative AI in building ALBA

This note follows the ACM Policy on Authorship, which asks authors to disclose generative AI use in proportion to how much content it produced.

## Tool

Anthropic's Claude, a large language model assistant, used through the Claude app between October and November 2026.

## What it was used for

| Part | How the assistant was used | What the authors did |
|---|---|---|
| Collection scripts (`scripts/collection/`) | drafted the code (crawl, download, retries, long-programme video, Wayback recovery, fixed IDs) and revised it after each run | specified what to collect and keep, ran every script on university servers, checked outputs, decided exclusions and storage |
| Analysis scripts (`scripts/experiments/`, E1-E4) | drafted the code, proposed methods and settings (e.g. perceptual-hash thresholds, static-frame and time-offset filters, retrieval models) | chose which analyses to run, ran them, inspected samples (e.g. the footage-reuse check sheet) and asked for corrections where results looked wrong |
| Loader, README, licences, datasheet | drafted the text and code | reviewed and edited, chose the licences |
| Paper text | drafted all sections from the results, and revised them in several rounds | set the scope, contribution and venue, corrected statements (e.g. the reading of the title-language results and the footage-reuse check), reviewed and edited the final text |
| Figure 1 and Tables 1-4 | produced the figure code and table layout from the result files | checked every number against the script outputs |

## What it was not used for

- No data was generated or labelled by the assistant: all media and text come from VOA, and all labels come from the scripts and models described in the paper (MMS-LID, MMS-1b-all, mE5, GlotLID).
- The assistant did not run code on the data; all runs happened on the authors' infrastructure.

## Prompts

The work was done in an ongoing conversation rather than with fixed prompts, so prompts are not reproduced verbatim. The decisions that shaped the resource (which services and languages to include, what counts as a kept item, the treatment of agency material, the release name and licences) were made by the authors.

## Responsibility

The authors take full responsibility for the code, data, text and figures.
