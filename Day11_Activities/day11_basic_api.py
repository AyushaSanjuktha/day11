import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("AI_API_KEY"))

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain Artificial Intelligence in 3 simple sentences.",
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful AI tutor. Use simple English.",
        temperature=1,
    ),
)

print("Response:")
print(response.text)

print("\nToken Usage:")
print("Input tokens:", response.usage_metadata.prompt_token_count)
print("Output tokens:", response.usage_metadata.candidates_token_count)