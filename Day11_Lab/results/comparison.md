# Comparison: LLM ticket classifier vs ML baseline

Test tickets: 30 (same split as Day 10, seed 42). LLM runs per variant: 3.
Model: gemini-3.5-flash-lite.
Prices used: $0.3/1M input tokens, $2.5/1M output tokens.

| Approach | Accuracy | Macro-F1 | Cost per 1k tickets (USD) | p95 latency (s) | Fallback rate | Avg attempts |
| --- | --- | --- | --- | --- | --- | --- |
| ML baseline (TF-IDF + LogReg) | 0.867 ± 0.000 | 0.881 ± 0.000 | 0.0000 | 0.001 | 0.0% | 1.00 |
| LLM zero-shot | 0.733 ± 0.027 | 0.739 ± 0.048 | 0.0776 | 6.114 | 0.0% | 1.04 |
| LLM few-shot | 0.867 ± 0.000 | 0.881 ± 0.000 | 0.1902 | 11.224 | 0.0% | 1.04 |

(± is the standard deviation across runs.)

## Per-class report: ML baseline (TF-IDF + LogReg)
```
              precision    recall  f1-score   support

         Low      0.909     1.000     0.952        10
      Medium      0.667     0.857     0.750         7
        High      1.000     0.700     0.824        10
    Critical      1.000     1.000     1.000         3

    accuracy                          0.867        30
   macro avg      0.894     0.889     0.881        30
weighted avg      0.892     0.867     0.867        30

```

## Per-class report: LLM zero-shot
```
              precision    recall  f1-score   support

         Low      0.714     1.000     0.833        10
      Medium      0.571     0.571     0.571         7
        High      0.833     0.500     0.625        10
    Critical      0.667     0.667     0.667         3

    accuracy                          0.700        30
   macro avg      0.696     0.685     0.674        30
weighted avg      0.716     0.700     0.686        30

```

## Per-class report: LLM few-shot
```
              precision    recall  f1-score   support

         Low      0.909     1.000     0.952        10
      Medium      0.667     0.857     0.750         7
        High      1.000     0.700     0.824        10
    Critical      1.000     1.000     1.000         3

    accuracy                          0.867        30
   macro avg      0.894     0.889     0.881        30
weighted avg      0.892     0.867     0.867        30

```

## Recommendation

For this ticket data, I recommend the ML baseline (TF-IDF + Logistic Regression). On the same 30 tickets it matched the best LLM variant (accuracy 0.867, macro-F1 0.881), costs nothing, and answers in about 1 millisecond. The LLM few-shot variant reached the same score but cost about $0.19 per 1,000 tickets and had a p95 latency of 11 seconds. Zero-shot was cheaper ($0.08 per 1,000) but less accurate (0.733) and varied between runs (0.70 to 0.77) even at temperature 0. The ML model works well here because the dataset is small and has few repeated ticket types. I would choose an LLM when there is no labelled data, when the categories change often, or when tickets need real language understanding. In that case I would use few-shot, since the examples made the output more accurate and stable. Limits: only 30 tickets and 3 runs because of free-tier limits, synthetic data, and costs are calculated at list prices.