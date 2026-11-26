import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

from pathlib import Path
load_dotenv()

client = genai.Client(api_key=os.getenv("AI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

# 1. Load the prompt template
BASE_DIR = Path(__file__).resolve().parents[2]

template_path = BASE_DIR / "prompts" / "ticket_classifier_v1.txt"

template = template_path.read_text(encoding="utf-8")


# 2. Few-shot example library
examples_library = [
    
    {
        "keywords": ["website", "error", "loading", "server"],
        "example": """
Input:
Title: Website not loading
Description: The website shows a 500 server error.

Output:
Category: Technical Issue
Priority: Critical
Summary: Website is unavailable due to a server error.
Urgent: True
"""
    },
    {
        "keywords": ["button", "colour", "color", "font", "design"],
        "example": """
Input:
Title: Change button colour
Description: Please make the Save button blue.

Output:
Category: UI Enhancement
Priority: Low
Summary: Customer requests a button colour change.
Urgent: False
"""
    },
    {
        "keywords": ["search", "results", "product"],
        "example": """
Input:
Title: Search results not relevant
Description: Searching for mouse shows bedsheets first.

Output:
Category: Search
Priority: Medium
Summary: Search results are not matching the customer's query.
Urgent: False
"""
    },
    {
    "keywords": ["payment", "failed", "transaction", "refund"],
    "example": """
Input:
Title: Payment failed
Description: Customer cannot complete payment.

Output:
Category: Billing
Priority: High
Summary: Customer is unable to complete a payment.
Urgent: True
"""
}
]


# 3. Dynamically select few-shot examples
def select_examples(ticket, max_examples=2):

    text = (
        ticket["title"] + " " + ticket["description"]
    ).lower()

    selected = []

    for item in examples_library:
        if any(keyword in text for keyword in item["keywords"]):
            selected.append(item["example"])

        if len(selected) >= max_examples:
            break

    # Use a default example if no keyword matches
    if not selected:
        selected.append(examples_library[0]["example"])

    return "\n".join(selected)


# 4. Build the final prompt
def build_prompt(ticket):

    examples = select_examples(ticket)

    prompt = template.format(
        examples=examples,
        ticket_id=ticket["ticket_id"],
        title=ticket["title"],
        description=ticket["description"],
        channel=ticket["channel"]
    )

    return prompt


# 5. Test the prompt template
sample_ticket = {
    "ticket_id": "T0001",
    "title": "Search results not relevant",
    "description": "Searching for mouse shows bedsheets first.",
    "channel": "Portal"
}

final_prompt = build_prompt(sample_ticket)

test_cases = [
    {
        "ticket_id": "T0001",
        "title": "Search results not relevant",
        "description": "Searching for mouse shows bedsheets first.",
        "channel": "Portal"
    },
    {
        "ticket_id": "T0002",
        "title": "Change button colour",
        "description": "Please make the Save button blue.",
        "channel": "Chat"
    },
    {
        "ticket_id": "T0003",
        "title": "Website not loading",
        "description": "The website shows a 500 server error.",
        "channel": "Phone"
    },
    {
        "ticket_id": "T0004",
        "title": "Payment failed",
        "description": "Customer cannot complete payment.",
        "channel": "Portal"
    },
    {
        "ticket_id": "T0005",
        "title": "Font too small",
        "description": "FAQ answers are difficult to read on mobile.",
        "channel": "Chat"
    }
]
# 8. Send prompts to Gemini and save outputs
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

log_path = OUTPUT_DIR / "prompt_template_test_log.txt"

with open(log_path, "w", encoding="utf-8") as log:
    for ticket in test_cases:
        print(f"\nSending {ticket['ticket_id']} to Gemini...")

        prompt = build_prompt(ticket)

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2
                )
            )

            output = response.text or "No output returned"

            required_fields = [
                "Category:",
                "Priority:",
                "Summary:",
                "Urgent:"
            ]

            passed = all(
                field.lower() in output.lower()
                for field in required_fields
            )

            log.write(f"Template Version: v1\n")
            log.write(f"Ticket ID: {ticket['ticket_id']}\n")
            log.write(f"Model: {MODEL}\n")
            log.write(f"Output:\n{output}\n")
            log.write(f"Test Passed: {'Yes' if passed else 'No'}\n")
            log.write("-" * 50 + "\n")

            log.flush()

            print("Response received.")
            print("Test Passed:", passed)

        except Exception as error:
            log.write(f"Ticket ID: {ticket['ticket_id']}\n")
            log.write(f"API Error: {error}\n")
            log.write("-" * 50 + "\n")
            log.flush()

            print("Error:", error)
            break

        time.sleep(13)

print(f"\nTest log saved at: {log_path}")


# 7. Test dynamic example selection
print("\n========== FIVE PROMPT TESTS ==========")

for ticket in test_cases:
    print(f"\nTicket: {ticket['ticket_id']}")

    selected_examples = select_examples(ticket)

    print("Selected few-shot example:")
    print(selected_examples)

    prompt = build_prompt(ticket)

    print("\nPrompt generated successfully:", bool(prompt))