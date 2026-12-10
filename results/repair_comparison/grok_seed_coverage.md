# Grok 4.7 repair coverage

Each scored cell shows balanced accuracy as baseline → repair. Only finalized repairs and separately
labeled exploratory one-shot edits have scores. The exploratory edits were scored from saved replies
after their medium-reasoning attempts exceeded the output-token cap. There were no extra API calls for scoring.

| Seed | Mode | Setting | In-distribution | Deeper | Longer | Deeper and longer |
|---:|---|---|---:|---:|---:|---:|
| 167 | One-shot | High | 100.00% → 100.00% | 81.56% → 81.72% | 96.88% → 96.97% | 81.35% → 81.05% |
| 167 | Tool-Assisted V1 | High | 100.00% → 100.00% | 81.56% → 81.72% | 96.88% → 96.97% | 81.35% → 81.05% |
| 167 | Tool-Assisted V3 | High | 100.00% → 100.00% | 81.56% → 80.62% | 96.88% → 96.58% | 81.35% → 80.86% |
| 168 | One-shot | Medium, exploratory | 100.00% → 95.54% | 76.72% → 77.97% | 95.90% → 94.34% | 77.05% → 77.64% |
| 168 | Tool-Assisted V1 | High and medium failed | — | — | — | — |
| 168 | Tool-Assisted V3 | High | 100.00% → 92.86% | 76.72% → 69.06% | 95.90% → 93.46% | 77.05% → 70.12% |
| 169 | One-shot | Medium, exploratory | 100.00% → 97.32% | 73.44% → 72.97% | 93.95% → 91.11% | 71.97% → 69.82% |
| 169 | Tool-Assisted V1 | High and medium failed | — | — | — | — |
| 169 | Tool-Assisted V3 | High and medium failed | — | — | — | — |
