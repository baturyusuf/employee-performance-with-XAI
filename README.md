# Employee Performance with XAI

This repository implements a publication-grade **leakage-aware XAI audit protocol** for employee-performance modelling. It is a research and reproducibility package, not an autonomous or deployment-ready HR system.

> **Research use only.** Nothing here authorizes hiring, firing, promotion, compensation, discipline, ranking, screening, or another individual employment decision. The evidence does not establish causality, legal compliance, fairness, human usefulness, or deployment readiness.

## Submission history and related repositories

*This section was added on 14 December 2026. Adding it changed no file other than this README.*

A manuscript on stages 1–5 of the ordinal model selection study, *Which metric should choose the model? Selection criteria, class weighting and endpoint recall in tabular ordinal classification*, was submitted to *Computational Statistics* on 30 November 2026 and rejected on 3 December 2026. It is not under consideration at any journal. The submitted version is tag `compstat-v2` of XAI-thesis-work-1; tag `compstat-v1` (25 November 2026) marks a version prepared for that submission that was revised further and not uploaded.

The study was then extended with certified selection rules for the endpoint categories and a confirmatory stage on nine further data sources. A manuscript on the extended study, which uses the results of stages 1–5 without change, has since been submitted to a journal. These two manuscripts, the earlier manuscript submitted to *Computational Statistics* (rejected on 3 December 2026) and the manuscript on the extended study, are the only manuscripts based on these repositories that have been submitted to a journal.

| Repository | Content | Version | Earlier manuscript (*Computational Statistics*) | Manuscript on the extended study |
|---|---|---|---|---|
| [XAI-thesis-work-1](https://github.com/baturyusuf/XAI-thesis-work-1) | Stages 1–5: code, protocols, freeze records and aggregate results; sources of the earlier manuscript | commit `8fd8fe5` (tag `compstat-v2`); stage-5 protocol in commit `66e426e` | yes | yes (stages 1–5) |
| [employee-performance-with-XAI](https://github.com/baturyusuf/employee-performance-with-XAI) | Source of five reused files: proportional-odds estimator, shared preprocessor and RPS function | commit `c7f7729` | yes | yes |
| [ordinal-model-selection](https://github.com/baturyusuf/ordinal-model-selection) | Certified selection rules, comparisons, simulations and the analysis of the confirmatory stage | commit `0ffef5b` (10 December 2026) | no | yes |
| [ordinal-selection-confirmatory-test](https://github.com/baturyusuf/ordinal-selection-confirmatory-test) | Registration, published before any model was fitted, and results of the confirmatory stage | tag `prereg-v1` (commit `b151ee6`, 7 December 2026) | no | yes |

### Journal names and revision plans in this repository

Some folders and branches of this repository name journals or describe review rounds and revisions. They are preparation drafts and plans, not records of submissions, journal reviews or editorial decisions:

- `manuscript/mdpi_information/` (on every branch): a draft manuscript package for *Information* (MDPI), a journal that was considered and then dropped; nothing was submitted;
- `reports/submission_eswa/` (branches `codex/eswa-submission-preparation` and `codex/ocea-methodology`): a submission package prepared for *Expert Systems with Applications*, which was not submitted;
- `reports/research_log/major_revision_v3/`, `reports/research_log/major_revision_round2/`, `reports/submission_ready/`, the branch `revision/round2-major-v4` and the folders `reports/major_revision_*_runs/` on `chore/zed-agent-architecture-v1`: revisions made in response to internal, AI-assisted reviews, not to journal reviews.

No manuscript on the employee-performance study in this repository has been submitted to any journal. The repository is used in submitted work only through the five source files at commit `c7f7729` that the ordinal model selection study reuses (see the table above). That commit is on the branches `codex/eswa-submission-preparation` and `codex/ocea-methodology`; their names are planning names.

## Canonical v2 evidence

The canonical technical evidence package is complete and validated on `finalization/leakage-aware-v2`.

| Identity | Value |
| --- | --- |
| Canonical run | `canonical_v2_20260714T221501Z_483f96f` |
| Clean generation commit | `483f96fdbaab16cb0f32d03d9dbe676a759af44a` |
| Config SHA-256 | `51415c2ce68c89d9ce2b042b0a7a811fe3e98180b72460006f9d0465f6bf49b7` |
| Source-tree SHA-256 | `f1e358e99914563305428cece1b1595bc76a58643184407ec5b222162d650332` |
| Core scientific-input SHA-256 | `06c507bee525ea1daca43b61249764007d4d8baaa05c9333f23446ea723ce160` |
| Supplementary scientific-input SHA-256 | `caffb945d15f990e3a789e9707f7a8a9115be31fecbbd705822994a10cfaf151` |
| Canonical acceptance | 752 pytest passes, 2 skips, 11 subtests; 179 unittest passes, 1 skip |
| Scientific network/API use | zero attempted network operations; zero paid API calls |

The authoritative compact receipt is [`15_canonical_evidence_receipt.json`](reports/research_log/finalization_v2/15_canonical_evidence_receipt.json). Current status, decisions, commands, tests, issues, and blockers are maintained under [`reports/research_log/finalization/`](reports/research_log/finalization/) and [`reports/research_log/finalization_v2/`](reports/research_log/finalization_v2/).

## Tracked manuscript-support assets

GitHub contains a deterministic, source-mapped export at [`manuscript/mdpi_information/assets/`](manuscript/mdpi_information/assets/). It was generated from the validated canonical run without refitting models or recomputing scientific evidence. The compact package contains 109 files and 10,338,351 bytes; its closed-world manifest SHA-256 is `fbe7355b956df01ad9817f27b42dc13c0f3e0e33e7f0e5c42a2477beb9d001e1`.

The package includes:

- all seven main figures and three supplementary figures in 300-DPI PNG and safe, editable SVG;
- captions and alt text for every figure;
- eight manuscript-ready main tables plus three supplementary tables in CSV and Markdown;
- exact canonical source-table copies and figure-source CSV files;
- full-precision values, four-decimal display values, denominators, intervals, uncertainty methods, and row-level source references for table records;
- figure, table, result, and claim-boundary source maps;
- a complete evidence ledger, exact-results JSON, insertion guide, and closed-world checksum manifest.

Start with the [asset guide](manuscript/mdpi_information/assets/README.md), [figure/table insertion guide](manuscript/mdpi_information/assets/handoff/figure_table_insertion_guide.md), [claim-boundary handoff](manuscript/mdpi_information/assets/handoff/claim_boundary_handoff.md), or [package manifest](manuscript/mdpi_information/assets/manifests/manuscript_asset_manifest.json).

### Main figures

| Figure | Subject | PNG | SVG |
| --- | --- | --- | --- |
| 1 | Leakage-aware audit rationale and technical protocol | [PNG](manuscript/mdpi_information/assets/figures/main/figure_01_audit_protocol.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_01_audit_protocol.svg) |
| 2 | Four-model nested benchmark | [PNG](manuscript/mdpi_information/assets/figures/main/figure_02_model_benchmark.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_02_model_benchmark.svg) |
| 3 | Feature-policy sensitivity | [PNG](manuscript/mdpi_information/assets/figures/main/figure_03_feature_policy_sensitivity.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_03_feature_policy_sensitivity.svg) |
| 4 | Cross-fitted sigmoid calibration | [PNG](manuscript/mdpi_information/assets/figures/main/figure_04_calibration.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_04_calibration.svg) |
| 5 | Exact-fold OOF grouped SHAP | [PNG](manuscript/mdpi_information/assets/figures/main/figure_05_global_grouped_shap.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_05_global_grouped_shap.svg) |
| 6 | OOF SHAP stability | [PNG](manuscript/mdpi_information/assets/figures/main/figure_06_shap_stability.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_06_shap_stability.svg) |
| 7 | HRDataset_v14 mapped-target replication | [PNG](manuscript/mdpi_information/assets/figures/main/figure_07_hrdataset_replication.png) | [SVG](manuscript/mdpi_information/assets/figures/main/figure_07_hrdataset_replication.svg) |

The manuscript sequence intentionally maps canonical benchmark Figure 3 to manuscript Figure 2 and canonical feature-policy Figure 2 to manuscript Figure 3. [`figure_number_mapping.csv`](manuscript/mdpi_information/assets/manifests/figure_number_mapping.csv) records the exact mapping and hashes. Figure 1 is a post-canonical presentation rendering of the frozen audit protocol; the remaining main figures are byte-for-byte canonical copies.

### Main tables

| Table | Subject | Manuscript-ready CSV |
| --- | --- | --- |
| 1 | Datasets, targets, support, and analytical roles | [CSV](manuscript/mdpi_information/assets/tables/main/table_01_datasets.csv) |
| 2 | Prespecified feature-governance policies | [CSV](manuscript/mdpi_information/assets/tables/main/table_02_feature_governance.csv) |
| 3 | Ten-by-five nested OOF four-model benchmark | [CSV](manuscript/mdpi_information/assets/tables/main/table_03_nested_benchmark.csv) |
| 4 | Matched-fold feature-policy sensitivity | [CSV](manuscript/mdpi_information/assets/tables/main/table_04_feature_policy_sensitivity.csv) |
| 5 | Raw and cross-fitted sigmoid probability metrics | [CSV](manuscript/mdpi_information/assets/tables/main/table_05_calibration.csv) |
| 6 | Grouped SHAP attribution and stability | [CSV](manuscript/mdpi_information/assets/tables/main/table_06_shap_attribution_stability.csv) |
| 7 | Support-aware subgroup and proxy diagnostics | [CSV](manuscript/mdpi_information/assets/tables/main/table_07_subgroup_proxy_diagnostics.csv) |
| 8 | HRDataset_v14 mapped-target replication | [CSV](manuscript/mdpi_information/assets/tables/main/table_08_hrdataset_replication.csv) |

The exact numerical handoff is [`manuscript_exact_results.json`](manuscript/mdpi_information/assets/handoff/manuscript_exact_results.json); the 221-row traceability ledger is [`manuscript_evidence_ledger.csv`](manuscript/mdpi_information/assets/handoff/manuscript_evidence_ledger.csv). These are aggregate result records, not employee-level observations.

## What remains local

The complete canonical evidence package contains 545 files and approximately 446.6 MB. It remains Git-ignored at `reports/manuscript_final/canonical_v2_20260714T221501Z_483f96f/`. The tracked compact export deliberately excludes:

- raw or interim datasets and employee identifiers;
- employee-level OOF predictions and local SHAP rows;
- fitted models, calibrator internals, bootstrap indices, and training partitions;
- caches, temporary directories, environments, and secrets.

Those local materials remain bound by the canonical receipt and closed-world manifests. Publication through a separate GitHub Release or repository archive requires explicit licence, redistribution, ethics, and historical-publication decisions. The compact Git package is sufficient for manuscript figures, tables, numerical cells, and scientific source tracing.

## Frozen scientific protocol

- Main identity: leakage-aware XAI audit protocol.
- Reference model: XGBoost.
- Baselines: multinomial Logistic Regression, Random Forest, and LightGBM.
- Nested evaluation: 10 outer folds × 5 inner folds.
- Primary selection metric: macro-F1.
- Secondary/tie-break metric: QWK inside the inclusive `0.001` macro-F1 tie pool.
- Calibration: predeclared cross-fitted sigmoid calibration.
- Uncertainty: paired sample-level OOF bootstrap with 5,000 draws where applicable.
- XAI: exact-fold OOF grouped SHAP from the persisted prediction-producing outer-fold model.
- Fairness: support-aware descriptive subgroup/proxy diagnostics only.
- Counterfactual evidence: supplementary heuristic-search success only.
- LLM, chatbot, and agent evaluations: excluded from the core scientific paper.
- Human evaluation: none.

The primary INX policy excludes `Age`, `Gender`, `MaritalStatus`, `EmpDepartment`, `EmpLastSalaryHikePercent`, `Attrition`, `EmpNumber`, and the target `PerformanceRating`. The conservative HRDataset_v14 primary policy excludes department, position, employment-status, marriage, diversity-job-fair and identifier fields; raw hire dates; `Salary`; `State`; `Zip`; and `RecruitmentSource`.

SHAP values are noncausal raw-margin attributions. Sensitive-field removal does not prove fairness or eliminate proxy risk. HRDataset_v14 is an independently trained mapped-target replication, not locked INX-model transport. IBM and Employee Turnover results are supplementary task-transfer/robustness evidence and are not directly comparable with the primary task.

## Data, ethics, and publication limits

[`configs/data_acquisition.yaml`](configs/data_acquisition.yaml) pins local dataset hashes, schema, dimensions, and target support. Missing local inputs fail closed; recorded mirrors are not automatically approved download sources.

Manual blockers remain:

1. ethics/IRB institution, unit, reference number, date, and determination;
2. dataset authenticity, licence, citation, and redistribution review;
3. a separately authorized strategy for historical raw/noncanonical Git blobs;
4. author approval of supported/prohibited claim wording;
5. manuscript writing, journal metadata, and public Release/Zenodo/DOI publication.

No ethics approval, licence, DOI, release URL, or citation authority is invented here. See [`08_manual_submission_blockers.md`](reports/research_log/finalization_v2/08_manual_submission_blockers.md).

## Reproduction and validation

Use CPython 3.14 with the locked dependency contract:

```powershell
py -3.14 -m venv myenv
.\myenv\Scripts\python.exe -m pip install -r requirements.txt -c constraints/py314-lock.txt
```

Canonical build entry points:

```powershell
.\myenv\Scripts\python.exe -m src.experiments.build_manuscript_evidence --config configs/manuscript_final.yaml --scope core --run-id <run-id> --no-reuse-compatible
.\myenv\Scripts\python.exe -m src.experiments.build_manuscript_evidence --config configs/manuscript_final.yaml --scope supplementary --run-id <same-run-id> --no-reuse-compatible
.\myenv\Scripts\python.exe -m src.experiments.build_manuscript_evidence --config configs/manuscript_final.yaml --validate-run-id <same-run-id>
```

The compact export requires the verified local canonical root and publishes atomically:

```powershell
.\myenv\Scripts\python.exe -m tools.canonical_manuscript_asset_export
.\myenv\Scripts\python.exe -m tools.canonical_manuscript_asset_export --validate-only
```

Routine repository validation:

```powershell
.\myenv\Scripts\python.exe -m pytest -q
.\myenv\Scripts\python.exe -m unittest discover -s tests -q
.\myenv\Scripts\python.exe -m compileall -q src tests tools
.\myenv\Scripts\python.exe -m src.governance.ci_repository_gate --project-root .
```

Scientific execution is deny-all-network and deny-paid-API. [`.github/workflows/ci.yml`](.github/workflows/ci.yml) checks dependencies, tests, compilation, manuscript immutability, secrets, raw-data exposure, path portability, large files, issue-register integrity, and README links on pushes and pull requests.

## Reviewer and agent resumption order

Read [`AGENTS.md`](AGENTS.md), then:

1. [`CURRENT_STATUS.md`](reports/research_log/finalization/CURRENT_STATUS.md)
2. [`DECISION_LOG.md`](reports/research_log/finalization/DECISION_LOG.md)
3. [`NEXT_ACTIONS.md`](reports/research_log/finalization/NEXT_ACTIONS.md)
4. [`COMMAND_LOG.md`](reports/research_log/finalization/COMMAND_LOG.md)
5. [`TEST_LOG.md`](reports/research_log/finalization/TEST_LOG.md)
6. [`02_issue_register.csv`](reports/research_log/finalization_v2/02_issue_register.csv)
7. current branch, HEAD, `git status`, and `git diff`

Historical v1 runs, failed candidates, stage-validation packages, and early trials are audit chronology only. They must not replace the canonical identity or compact asset package documented above.

## Repository map

```text
configs/                              Frozen scope, acquisition, model, metric, and policy contracts
data/                                 Local inputs and tracked schema/provenance metadata
src/experiments/                      Core and supplementary scientific stages
src/explainability/                   Grouped-SHAP lineage and explainability code
src/governance/                       Run, provenance, claim, manifest, and publication contracts
tools/                                Deterministic compact manuscript-asset export
manuscript/mdpi_information/assets/  Tracked figures, tables, source maps, and handoff evidence
reports/manuscript_final/             Ignored complete canonical and historical evidence packages
reports/research_log/finalization/    Current interruption-safe status and logs
reports/research_log/finalization_v2/ Detailed audit, receipts, issues, and readiness records
tests/                                Unit, contract, integration, and publication-gate tests
manuscript/                           Author-owned manuscript files; technical finalization does not edit them
```

Every reported claim must trace to verified real input, the frozen protocol, correct uncertainty and claim boundaries, and artifacts from one clean run/config/commit identity.
