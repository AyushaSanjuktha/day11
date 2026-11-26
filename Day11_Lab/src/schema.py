from typing import Literal

from pydantic import BaseModel

Priority = Literal["Low", "Medium", "High", "Critical"]
LABELS: list[str] = ["Low", "Medium", "High", "Critical"]


class TicketPriority(BaseModel):
    """Structured output we expect from the LLM. Any other label fails validation."""

    priority: Priority
