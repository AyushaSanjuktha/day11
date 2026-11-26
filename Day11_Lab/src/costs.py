"""Token prices and the cost formula. Prices are USD per 1M tokens."""
import os

from dotenv import load_dotenv

load_dotenv()

# Defaults are placeholders. Check the Gemini pricing page for your model and set
# PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M in .env, and note the date in your report.
PRICE_INPUT_PER_M = float(os.environ.get("PRICE_INPUT_PER_M", "0.30"))
PRICE_OUTPUT_PER_M = float(os.environ.get("PRICE_OUTPUT_PER_M", "2.50"))


def cost_usd(input_tokens: int, output_tokens: int,
             price_in: float | None = None, price_out: float | None = None) -> float:
    """(input_tokens * price_in + output_tokens * price_out) / 1,000,000."""
    p_in = PRICE_INPUT_PER_M if price_in is None else price_in
    p_out = PRICE_OUTPUT_PER_M if price_out is None else price_out
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
