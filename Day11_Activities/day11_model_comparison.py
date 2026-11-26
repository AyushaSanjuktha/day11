import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("AI_API_KEY"))

# Same prompt for both models
prompt = "Explain Artificial Intelligence in 3 simple sentences."

# Paid-tier standard text prices per 1 million tokens (USD)
models = {
    "gemini-2.5-flash": {
        "input_price": 0.30,
        "output_price": 2.50,
    },
    "gemini-3.5-flash-lite": {
    "input_price": 0.30,
    "output_price": 2.50,
},
}

for model_name, prices in models.items():

    print(f"\n{'=' * 45}")
    print("Model:", model_name)

    start_time = time.perf_counter()

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful AI tutor. Use simple English.",
            temperature=0,
        ),
    )

    latency = time.perf_counter() - start_time

    # Extract token usage
    input_tokens = response.usage_metadata.prompt_token_count
    output_tokens = response.usage_metadata.candidates_token_count

    # Calculate estimated paid-tier cost
    cost = (
        input_tokens * prices["input_price"]
        + output_tokens * prices["output_price"]
    ) / 1_000_000

    print("Response:", response.text)
    print("Input tokens:", input_tokens)
    print("Output tokens:", output_tokens)
    print("Latency:", round(latency, 3), "seconds")
    print("Estimated cost: $", f"{cost:.8f}")