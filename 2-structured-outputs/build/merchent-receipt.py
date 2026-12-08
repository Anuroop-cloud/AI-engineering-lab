#Extract {merchant, date, amount, category} from 20 messy receipt texts with a Pydantic model 
# and structured outputs. Count validation failures and wrong values separately, 
# then add one retry with the error message.

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class Receipt(BaseModel):

    model_config = ConfigDict(extra="forbid")

    merchant: str = Field(
        description="Name of the merchant or business."
    )
    date: date = Field(
        description="Date of the transaction in YYYY-MM-DD format."
    )
    amount: float = Field(
        gt=0,
        description="Final total amount paid, not the subtotal."
    )
    category: Literal[
        "groceries",
        "dining",
        "transport",
        "shopping",
        "health",
        "utilities",
        "entertainment",
        "other"
    ] = Field(
        description="Category that best describes the transaction."
    )

class receiptExtraction(BaseModel):
    model_config=ConfigDict(extra="forbid")
    action_items:list[Receipt]
