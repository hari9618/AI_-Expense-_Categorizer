"""
parser.py
Pydantic Output Parser for the Expense Categorizer.
Defines the structured output schema and the LangChain parser instance.
"""

from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser


class ExpenseOutput(BaseModel):
    """
    Structured output schema for a single expense classification.
    Maps to the expected output defined in the problem statement.
    """

    expense_category: str = Field(
        description=(
            "The primary category of the expense. "
            "Examples: Food & Dining, Transportation, Utilities, Healthcare, "
            "Entertainment, Shopping, Travel, Education, Personal Care, "
            "Rent & Housing, Investments & Savings, Miscellaneous."
        )
    )

    expense_type: str = Field(
        description=(
            "Whether the expense is 'Essential' (necessary for daily life, "
            "e.g., groceries, rent, electricity) or "
            "'Non-Essential' (discretionary spending, e.g., movies, luxury items, dining out). "
            "Use 'Unclear' only when the description is genuinely too ambiguous to determine."
        )
    )

    confidence_note: str = Field(
        description=(
            "A short, clear explanation (1-2 sentences) of why this category and type were chosen. "
            "If the input is ambiguous, mention that and explain the conservative choice made."
        )
    )


# ── Single shared parser instance used across the app ──────────────────────
pydantic_parser = PydanticOutputParser(pydantic_object=ExpenseOutput)
