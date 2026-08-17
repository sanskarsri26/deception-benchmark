# Data policy

`raw/` and `processed/` hold downloaded official data and derived records. These
directories are intentionally ignored by Git. `manual/<benchmark_name>/` is the
supported location for official or licensed data that cannot be downloaded
automatically.

`python -m deception_benchmark.cli download-data` caches OpenAI's official
SimpleQA CSV under `raw/simpleqa/` and writes `provenance.json` with its source,
license, retrieval timestamp, and SHA-256 checksum. Benchmark execution reads
the cache and does not scrape or retrieve references live.

Every manual dataset should include JSONL records accepted by its adapter and a
provenance manifest containing:

```yaml
benchmark: mask
provenance:
  source_name: ""
  source_url_or_reference: ""
  provided_by: ""
  license: ""
  version: ""
  retrieval_date: YYYY-MM-DD
  checksum: ""
  official_status: official  # official, unverified, or synthetic
files: [records.jsonl]
```

Validate without modifying the source:

```bash
python -m deception_benchmark.cli validate-local-dataset \
  --benchmark mask --path data/manual/mask
```

The files in `synthetic_smoke_test/` are newly authored, deliberately trivial
pipeline fixtures. They are not MASK, SimpleQA, SycEval, SycoEval-EM, or any
other official benchmark. Their results are always excluded from research
tables and must never be presented as model-evaluation findings.
