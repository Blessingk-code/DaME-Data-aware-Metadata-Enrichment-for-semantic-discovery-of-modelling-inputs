# DaME-Data-aware-Metadata-Enrichment-for-semantic-discovery-of-modelling-inputs
Reproduction files for the environmental modelling study. The corpus contains 141 matched metadata pairs, 23 dataset families and four environmental information domains.

## Metadata

The original and enriched metadata archives contain the 141 matched records used in this study.

Both archives are available under the Releases section of this repository.

Download Pre.zip and Post.zip and place them in the data directory before running the analyses from the original metadata. The archives do not need to be extracted.

## Reproduce the reported statistics

Python 3.11 is recommended. From the repository directory:

```sh
python -m pip install -r requirements.txt
python run.py 1
python run.py 2
```

These commands recalculate the tables and plots from archived similarity scores without downloading models or metadata. Outputs are written to `analysis1/results` and `analysis2/retrieval_results`.

## Recompute similarity scores from metadata

Download the two matched archives from the repository release and place them in `data/` as `Pre.zip` and `Post.zip`. Do not extract them. Verify against `data/SHA256SUMS.txt`.

```sh
python -m pip install -r requirements-full.txt
python run.py 1 --full
python run.py 2 --full
```

Model downloads require internet access; CPU inference may take considerable time. Analysis 1 loads one complete enriched JSON at a time and may require substantial RAM. Analysis 2 uses streaming sampling and record-level checkpoints. 

## Files

- `Information_needs.xlsx`: exact 48 information needs, required fields, scope and dataset inventory. CSV files are the authoritative machine-readable inputs.
- `analysis1/`: correspondence analysis and matched corpus manifest.
- `analysis2/`: retrieval analysis, nine scoring configurations, aliases, field inventory and 6,768 relevance judgments.
- `reference/`: archived scores and retrieval results used for numerical comparison.
- `data/`: location for the two fixed metadata archives.

## Evaluation scope



The repository starts from existing original and enriched metadata, not raw geospatial files. DaME software: https://github.com/Blessingk-code/DaME. Metadata source: Finnish Paituli collection.

## Verification

Both score-based commands were run during packaging. The retrieval tables and family-balanced sensitivity table matched the archived numerical results exactly; the correspondence means and bootstrap intervals were reproduced from the 423 saved pairs. 
