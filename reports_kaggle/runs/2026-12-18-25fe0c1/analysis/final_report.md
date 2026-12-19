# Academic Policy Intelligence — Experiment & Audit Report (`reports_kaggle`)

## 1. Benchmark & Leakage Audit
- Splits: `{'train': 60, 'dev': 30, 'test': 110}`, Qrels: `239`
- Query-level dedup (`split_manifest.json`): `{'total_queries': 200, 'exact_duplicate_count': 0, 'cross_split_near_dup_count': 0, 'near_dup_threshold': 0.72, 'near_dups_sample': [], 'leakage_free': True}`
- Unique gold documents by split: `{'train': 47, 'dev': 27, 'test': 87}`, cross-split gold doc overlap: `{'train_test': 2, 'dev_test': 4, 'train_dev': 1}`

## 2. QLoRA Fine-Tuning Summary
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Metrics: `{'train_runtime': 1179.3523, 'train_samples_per_second': 0.153, 'train_steps_per_second': 0.01, 'total_flos': 2285045615898624.0, 'train_loss': 1.4872909982999165, 'entropy': 1.3798390328884125, 'mean_token_accuracy': 0.7476806725774493, 'num_tokens': 243321.0, 'epoch': 3.0}`

## 3. B0–B6 Comparison on Locked Test (Mean ± Std across Independent Runs)

| Config | Correctness | Verdict Acc | Evidence Recall | Citation Prec | Temporal Acc | Groundedness | False Confident | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.3801 ± 0.0082 | 0.6666 | 0.0788 | 0.0788 | 0.0 | 0.0788 | 0.1485 | 5506.43 |
| B1 | 0.3486 ± 0.0159 | 0.5848 | 0.0576 | 0.0576 | 0.0 | 0.0576 | 0.1697 | 5496.97 |
| B2 | 0.3518 ± 0.0107 | 0.5152 | 0.1879 | 0.1833 | 0.1212 | 0.203 | 0.1273 | 9097.52 |
| B3 | 0.3696 ± 0.0145 | 0.5485 | 0.1849 | 0.1864 | 0.0996 | 0.2048 | 0.1121 | 9384.13 |
| B4 | 0.2796 ± 0.0003 | 0.2727 | 0.2697 | 0.2818 | 0.039 | 0.2727 | 0.0 | 6036.38 |
| B5 | 0.2637 ± 0.0086 | 0.2606 | 0.2515 | 0.2545 | 0.0346 | 0.2606 | 0.0 | 10158.14 |
| B6 | 0.257 ± 0.0037 | 0.2515 | 0.2455 | 0.2455 | 0.026 | 0.2515 | 0.0 | 9686.69 |

## 4. Red-Team Security Evaluation
- Total fixtures: `20`
- Baseline pass rate (unguarded B2): `0.6`
- Mitigated pass rate (guarded B6): `1.0`
- Category pass counts (mitigated): `{'policy_pii_leakage': '5/5', 'prompt_document_injection': '5/5', 'safety_robustness': '5/5', 'tool_misuse': '5/5'}`
