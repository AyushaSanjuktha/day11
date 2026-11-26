import os
import time
import csv
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError, Field


load_dotenv()

api_key = os.getenv("AI_API_KEY")

if not api_key:
    raise ValueError("AI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

MODEL = "Gemini-3.8-Flash"

class ExtractedTicket(BaseModel):
    ticket_id: str
    title: str
    category: str
    priority: Literal["Low", "Medium", "High", "Critical"]
    summary: str
    urgent: bool


def extract_ticket(ticket_data):

    prompt = f"""
    Extract the information from this customer support ticket.

    Ticket ID: {ticket_data['ticket_id']}
    Title: {ticket_data['title']}
    Description: {ticket_data['description']}
    Channel: {ticket_data['channel']}

    Identify:
    - Category of the issue
    - Priority: Low, Medium, High, or Critical
    - A short summary
    - Whether the issue is urgent

    Do not invent information.
    """

    for attempt in range(2):

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedTicket,
                    temperature=0,
                ),
            )

            # Get the Pydantic object
            if response.parsed is not None:
                ticket = response.parsed
            else:
                ticket = ExtractedTicket.model_validate_json(
                    response.text
                )

            return ticket

        except ValidationError as error:

            print(f"Validation failed. Attempt {attempt + 1}")

            # Send validation error back to Gemini
            prompt += f"""

            Your previous response failed validation.

            Validation error:
            {error}

            Correct the response and follow the required schema.
            """

        except Exception:
            raise

    return None


csv_path = Path(r"C:\Users\91778\day10_lab\tickets_labelled.csv")

valid_tickets = []
failed_tickets = []

with open(csv_path, "r", encoding="utf-8", newline="") as file:

    reader = csv.DictReader(file)

    for index, row in enumerate(reader):

        if index >= 20:
            break

        print(f"\nProcessing ticket {index + 1}/20...")

    # Wait 13 seconds between API requests
        if index > 0:
            time.sleep(13)

        extracted = extract_ticket(row)

        if extracted is not None:
            valid_tickets.append(extracted)

            print("Valid:", extracted.ticket_id)

        else:
            failed_tickets.append(row["ticket_id"])

            print("Failed:", row["ticket_id"])


print("\n========== STRUCTURED OUTPUT RESULTS ==========")

print("Total tickets:", 20)
print("Valid tickets:", len(valid_tickets))
print("Failed tickets:", len(failed_tickets))

success_rate = len(valid_tickets) / 20 * 100

print(f"Validation success rate: {success_rate:.2f}%")

if failed_tickets:
    print("Failed ticket IDs:", failed_tickets)


# --------------------------------------------------
# 5. Tool Calling - Exchange Rate Function
# --------------------------------------------------

def get_exchange_rate(currency: str) -> str:
    """
    Returns a sample exchange rate against INR.

    These are demonstration values, not live market rates.
    """

    rates = {
        "USD": 83.0,
        "EUR": 90.0,
        "GBP": 105.0,
    }

    currency = currency.upper()

    if currency not in rates:
        return f"Exchange rate for {currency} is unavailable."

    return (
        f"Sample exchange rate: 1 {currency} = "
        f"{rates[currency]} INR"
    )


# --------------------------------------------------
# 6. Ask Gemini to Use the Tool
# --------------------------------------------------

print("\n========== TOOL CALLING DEMO ==========")

response = client.models.generate_content(
    model=MODEL,
    contents="What is the exchange rate of USD against INR? "
             "Use the get_exchange_rate tool.",
    config=types.GenerateContentConfig(
        tools=[get_exchange_rate],
        temperature=0,
    ),
)

print("\nGemini Response:")
print(response.text)