# CodeRouterBench BigCodeBench eligibility check

**Decision: reject for independent confirmation.** The pinned export provides complete token-price records, and the quality records fail a published grading cross-check. No flat confirmation Parquet was constructed.

| Source role | Task variants | All eight released scores zero | Variants in companion prompt export |
| --- | ---: | ---: | ---: |
| Train | 641 | 441 | 200 |
| Validation | 115 | 83 | 32 |
| Test | 341 | 226 | 115 |
| Total | 1,097 | 750 | 347 |

All 8,776 task × model cells have positive recorded input/output tokens, positive dollar estimates, and the `token_log_pricing` source flag. The dollar values reproduce the release's static model-token pricing to floating-point precision. The release associates each quality outcome and token record by task and backend model, with one row per pair. The export contains neither a provider call ID nor a call count that could independently certify a one-call pairing. It is the ID task-result table, while the release's OOD176 table explicitly summarizes agentic task executions. USD here is reconstructed under published token prices.

The exact 750-task all-zero count agrees with the companion team's reproduction notes. Their independent diagnostic reports that 91 of 318 nonempty saved responses passed local evaluation across a sample of 40 of these nominally all-zero tasks. Dropping the zero tasks would select on quality outcomes. The companion task-prompt export contains exactly the 347 variants with at least one positive released score and therefore cannot supply a neutral prompt subset. All 347 raw prompt strings match the upstream complete-prompt field after trimming, but only the companion prompt reconstruction has been checked, not the exact original ID call text.

Source task IDs can all be joined to BigCodeBench v0.1.4. The 1,097 variants share 732 upstream IDs. Of those, 110 occur under more than one source split, so a legitimate future replay would also require an upstream task-ID role firewall. A source-version match alone would leave the grading issue unresolved.

Reproduce the eligibility checks from this directory with Python and PyArrow installed:

```bash
python audit.py
```

The script reads the pinned inputs in this directory and its parent, prints split and integrity checks, and executes no archived model responses or benchmark tests. Recorded hashes are in `audit.json`.

- [CodeRouterBench ID quality and token-cost data, MIT release](https://huggingface.co/datasets/Lance1573/CodeRouterBench/tree/e567d89bdd569c9c74ffc7c7118e50d15e46b886)
- [CodeRouterBench released cost definition](https://huggingface.co/datasets/Lance1573/CodeRouterBench/blob/e567d89bdd569c9c74ffc7c7118e50d15e46b886/README.md)
- [Route Anything reconstructed prompt export](https://huggingface.co/datasets/Lance1573/route-anything-data/blob/bd361209720f27a2383857e314c554476bc81c5c/experiments_x/common/tasks.jsonl)
- [Route Anything published grading diagnostic summary](https://github.com/InfRec-Cardinal/route-anything/blob/main/docs/reproduction-september-2026.md)
- [Upstream BigCodeBench v0.1.4 prompt fields, Apache 2.0](https://huggingface.co/datasets/bigcode/bigcodebench/blob/b74c0d0bf70d2c0bc459be537895cca163007f1a/data/v0.1.4-00000-of-00001.parquet)
