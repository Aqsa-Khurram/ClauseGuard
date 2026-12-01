# Data validation report

## 1. Basic checks

| Dataset | Rows | Empty | Duplicates | Avg words | Labels |
|---|---|---|---|---|---|
| LEDGAR train | 60000 | 0 | 1440 | 114 | Governing Laws:3167, Notices:2493, Counterparts:2427, Entire Agreements:2340, Severability:1808 ... |
| LEDGAR test | 10000 | 0 | 105 | 108 | Governing Laws:582, Counterparts:490, Notices:422, Severability:412, Entire Agreements:376 ... |
| Risk train v2 (weak+generated) | *file not found* | | | | |
| Generated clauses (Qwen) | *file not found* | | | | |
| Risk hand-labelled (TEST) | 60 | 0 | 0 | 16 | low:30, medium:15, high:15 |
| Anomaly seed (TEST) | 56 | 0 | 0 | 16 | 0:28, 1:28 |
| Simplify train | *file not found* | | | | |
| Simplify test | *file not found* | | | | |

## 2. Leakage: test items found in training data (exact, or similarity >= 0.85)

- LEDGAR test vs LEDGAR train: exact=47, near-duplicate=656 of 2000 -> **CHECK**
    - (1.00) If any term, provision, covenant or restriction of this Agreement is held by a court of competent jurisdiction
    - (1.00) For a period of 12 months following the termination of the Executive’s employment with the Company for any rea
    - (1.00) THE INTERNAL LAW OF THE STATE OF NEW YORK SHALL GOVERN AND BE USED TO CONSTRUE THIS AMENDMENT WITHOUT GIVING E
- Risk hand-labelled (TEST) vs LEDGAR train: exact=0, near-duplicate=0 of 60 -> OK
- Anomaly seed (TEST) vs LEDGAR train: exact=0, near-duplicate=0 of 56 -> OK

## 3. Provenance (fill in by hand)

- Who wrote / labelled each TEST set? (the hand-labelled, anomaly and rewrite test sets were AI-written)
- Second annotator agreement (Cohen's kappa): run `agreement` below
- Share of a 100-row random sample of generated clauses whose label you would change: ____ %
- Real, anonymised contracts used for evaluation: ____