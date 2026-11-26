import time

from .classifier import GeminiBackend


def main():
    b = GeminiBackend(timeout_s=60)
    print("model:", b.model)
    t = time.perf_counter()
    try:
        r = b.generate('Return only JSON: {"priority": "Low|Medium|High|Critical"}',
                       "<ticket>Change button colour</ticket>")
        print("OK after", round(time.perf_counter() - t, 1), "s:", r)
    except Exception as e:
        print("FAILED after", round(time.perf_counter() - t, 1), "s:",
              type(e).__name__, str(e)[:600])


main()