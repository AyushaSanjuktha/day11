# Ticket LLM Lab (Day 11, AI03): LLM classifier vs ML baseline

Compares a Gemini zero-shot and few-shot ticket-priority classifier with the Day 10
TF-IDF + Logistic Regression baseline, on the same test split, for accuracy, macro-F1,
cost per 1k tickets and p95 latency.

## Setup
```bash
uv init ticket-llm-lab            # or use this folder
uv add google-genai pydantic pandas scikit-learn numpy python-dotenv pytest
cp .env.example .env              # then put your key in GEMINI_API_KEY
```
Put the instructor's `tickets_labelled.csv` in `data/`.

## Run
```bash
uv run python -m src.make_data                     # train/test split + few-shot prompt
uv run pytest                                      # unit tests, no API calls
uv run python -m src.evaluate --dry-run --runs 1   # check the pipeline, no API calls
uv run python -m src.evaluate --runs 3             # real run (see rate limits below)
```
Results: `results/calls_log.csv` and `results/comparison.md`.

## Notes
- Same test set as Day 10: `test_size=0.2`, stratified, `random_state=42`.
- Few-shot examples come from the training split only.
- Invalid model output is retried with the validation error; after the retries it falls back
  to "Medium" and is counted in the fallback rate.
- Free-tier Gemini keys have rate limits. Use `--delay` (seconds between calls) and `--limit`
  (number of test tickets) if you see 429 errors.
- Check the model name and prices for your key, and set them in `.env`.

## Recommendation
For this ticket data, I recommend the ML baseline (TF-IDF + Logistic Regression). On the same 30 tickets it matched the best LLM variant (accuracy 0.867, macro-F1 0.881), costs nothing, and answers in about 1 millisecond. The LLM few-shot variant reached the same score but cost about $0.19 per 1,000 tickets and had a p95 latency of 11 seconds. Zero-shot was cheaper ($0.08 per 1,000) but less accurate (0.733) and varied between runs (0.70 to 0.77) even at temperature 0. The ML model works well here because the dataset is small and has few repeated ticket types. I would choose an LLM when there is no labelled data, when the categories change often, or when tickets need real language understanding. In that case I would use few-shot, since the examples made the output more accurate and stable. Limits: only 30 tickets and 3 runs because of free-tier limits, synthetic data, and costs are calculated at list prices.
