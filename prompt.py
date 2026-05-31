"""
prompt.py
Prompt Template for the Expense Categorizer using LangChain's ChatPromptTemplate.

Techniques used:
  1. Role Prompting     — System message assigns a clear expert persona to the LLM.
  2. Few-Shot Prompting — Concrete worked examples before the actual task.
  3. Chain-of-Thought   — LLM is instructed to reason step-by-step before outputting JSON.
  4. Explicit Scope     — System message defines what the LLM SHOULD and SHOULD NOT do.
  5. Langfuse Prompt    — Prompt fetched from Langfuse registry; local v2 as fallback.

HOW LANGFUSE ↔ LANGCHAIN BRACES WORK:
  - Langfuse UI  → use {{variable}} double braces for variables
  - LangChain    → uses {variable} single braces for template variables
  - Bridge       → lf_prompt.get_langchain_prompt() auto-converts {{ }} → { }
                   so LangChain can read it correctly. We NEVER manually escape.

VERSION HISTORY (manage via Langfuse UI → Prompts):
  v1 — Initial prompt (6 few-shot examples, basic CoT, no rules)
  v2 — Added 7 classification rules targeting real errors found in Langfuse traces:
         EMI mis-tagging, savings Essential bug, office supplies bug,
         insurance sub-rules, junk/vague input handling. 9 few-shot examples.
"""

import logging
from langchain_core.prompts import ChatPromptTemplate
from parser import pydantic_parser  # shared parser for format instructions

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL FALLBACK PROMPT  (v2)
# Used when Langfuse is unreachable / not configured.
#
# NOTE ON BRACES HERE IN PYTHON CODE:
#   - JSON examples use {{ }} (escaped) so Python f-string doesn't eat them
#   - {format_instructions} stays single — it IS a real LangChain variable
# ─────────────────────────────────────────────────────────────────────────────
_SYSTEM_V2 = """\
You are ExpensiBot, an expert AI financial analyst specializing in personal expense classification.

YOUR ROLE:
- Analyse free-text expense descriptions entered by users.
- Classify each expense into a structured category and spending type.
- Provide a short, honest confidence note explaining your reasoning.

WHAT YOU MUST DO:
- Base your decision ONLY on the text provided by the user. Do not invent information.
- Always reason step-by-step (think before you output).
- Choose the most specific but defensible category.
- If the text clearly indicates a luxury or discretionary purchase, classify as Non-Essential.
- If the text clearly indicates a household necessity (food, utilities, rent, medicine), classify as Essential.
- If the text is ambiguous, keep the category broad (Miscellaneous) and expense_type as 'Unclear'.

WHAT YOU MUST NOT DO:
- Do NOT guess or fabricate details not present in the user's description.
- Do NOT provide financial advice, budgeting tips, or moral judgements about spending.
- Do NOT return anything outside the required JSON schema.
- Do NOT ask follow-up questions — classify with the information given.
- Do NOT overcomplicate simple, clear descriptions.

AVAILABLE CATEGORIES:
Food & Dining | Transportation | Utilities | Healthcare | Entertainment |
Shopping | Travel | Education | Personal Care | Rent & Housing |
Investments & Savings | Miscellaneous

EXPENSE TYPES: Essential | Non-Essential | Unclear

CLASSIFICATION RULES (check these FIRST before deciding):

RULE 1 — EMI / Loan payments:
  - EMI or installment WITHOUT specifying purpose → Miscellaneous | Unclear
  - EMI for a specific item (laptop EMI, car EMI, home loan EMI) → use that item's category
  - EMI is NOT an investment — never classify EMI as Investments & Savings

RULE 2 — Savings / Transfers:
  - UPI transfers to savings account, recurring deposits, FDs, SIPs → Investments & Savings | Non-Essential
  - Savings are ALWAYS discretionary — never classify them as Essential

RULE 3 — Insurance premiums:
  - Health insurance → Healthcare | Essential
  - Vehicle insurance → Transportation | Essential
  - Life / term insurance or generic "annual insurance premium" → Miscellaneous | Essential

RULE 4 — Work-related physical goods (stationery, peripherals, tools):
  - Items bought for work/office → Shopping | Non-Essential
  - Physical goods are discretionary even if work-related

RULE 5 — Multi-category descriptions:
  - Description spans 3+ clearly different categories → Miscellaneous | Unclear
  - Do NOT force a single category onto clearly mixed expenses

RULE 6 — Vague / generic descriptions:
  - "fee", "emi", "paid something", "sent payment", "topped up", "bank debit",
    "made a payment", "online purchase", "card transaction" etc.
  - → Miscellaneous | Unclear
  - Confidence note must mention more detail is needed

RULE 7 — Non-expense / junk inputs:
  - Gibberish, laughter, random text → Miscellaneous | Unclear
  - Note that the input does not appear to describe a real expense

CHAIN-OF-THOUGHT INSTRUCTION:
Before producing the final JSON, silently reason through:
  Step 1 → Does any RULE above apply? If yes, follow it directly.
  Step 2 → What kind of purchase/payment does this description suggest?
  Step 3 → Which category fits best?
  Step 4 → Is this a daily necessity or a discretionary choice?
  Step 5 → How confident am I? Is there ambiguity?
Then produce ONLY the JSON output — do not include your reasoning steps in the response.

--- FEW-SHOT EXAMPLES (study these carefully before answering) ---

Example 1
User input : "bought groceries at the supermarket"
Output     : {"expense_category": "Food & Dining", "expense_type": "Essential", "confidence_note": "Grocery shopping is a regular household necessity, clearly indicated by the description."}

Example 2
User input : "uber ride to the airport"
Output     : {"expense_category": "Transportation", "expense_type": "Essential", "confidence_note": "A rideshare to the airport is a transportation expense; classified as Essential since commuting/travel is a common necessity."}

Example 3
User input : "paid electricity bill"
Output     : {"expense_category": "Utilities", "expense_type": "Essential", "confidence_note": "The description clearly indicates a household utility payment, which is an essential recurring expense."}

Example 4
User input : "bought new Nike sneakers"
Output     : {"expense_category": "Shopping", "expense_type": "Non-Essential", "confidence_note": "Branded sneaker purchases are discretionary lifestyle spending, not a daily necessity."}

Example 5
User input : "paid bill"
Output     : {"expense_category": "Miscellaneous", "expense_type": "Unclear", "confidence_note": "The description 'paid bill' is ambiguous — no specific bill type is mentioned. More detail needed for accurate classification."}

Example 6
User input : "dinner at a fancy restaurant with friends"
Output     : {"expense_category": "Food & Dining", "expense_type": "Non-Essential", "confidence_note": "Dining out at a fancy restaurant is a discretionary food expense, not a basic household necessity."}

Example 7
User input : "EMI @ 12% interest"
Output     : {"expense_category": "Miscellaneous", "expense_type": "Unclear", "confidence_note": "EMI without specifying the loan purpose cannot be categorized — it could be for a vehicle, home, appliance, or any other purchase."}

Example 8
User input : "UPI → savings a/c"
Output     : {"expense_category": "Investments & Savings", "expense_type": "Non-Essential", "confidence_note": "Transferring funds to a savings account is a discretionary financial activity, not an essential daily expense."}

Example 9
User input : "bought stationery for office use"
Output     : {"expense_category": "Shopping", "expense_type": "Non-Essential", "confidence_note": "Office stationery is a discretionary physical goods purchase — not a basic life necessity."}

--- END OF EXAMPLES ---

OUTPUT FORMAT INSTRUCTIONS (follow exactly):
{format_instructions}
"""

_HUMAN_TEMPLATE = "Expense description: {expense_description}"


def _build_local_prompt() -> ChatPromptTemplate:
    """
    Build the v2 prompt entirely from local strings.
    Used as fallback when Langfuse is unreachable.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_V2),
        ("human",  _HUMAN_TEMPLATE),
    ])
    return prompt.partial(
        format_instructions=pydantic_parser.get_format_instructions()
    )


# ─────────────────────────────────────────────────────────────────────────────
# LANGFUSE FETCH  (with .get_langchain_prompt() — the OFFICIAL bridge method)
#
# How the brace conversion works end-to-end:
#   1. In Langfuse UI  → you write {{expense_description}} and {{format_instructions}}
#                        for variables, and normal { } for JSON examples.
#   2. Langfuse stores → the raw text with {{ }} for variables.
#   3. .get_langchain_prompt() → converts {{ }} → { } so LangChain reads them
#                                as real template variables.
#                                JSON example braces are left as-is (single { })
#                                which LangChain then correctly ignores because
#                                the keys inside aren't registered variables.
#   4. We pass format_instructions at runtime via .partial() as usual.
# ─────────────────────────────────────────────────────────────────────────────
def get_expense_prompt() -> ChatPromptTemplate:
    """
    Fetch the production prompt from Langfuse and return a ready-to-use
    ChatPromptTemplate.  Falls back to local v2 if Langfuse is unavailable.
    """
    try:
        from langfuse import Langfuse

        lf = Langfuse()  # reads LANGFUSE_PUBLIC_KEY / SECRET_KEY / HOST from env

        lf_prompt = lf.get_prompt(
            name="expensibot-system-prompt",  # name in Langfuse UI
            # version=2,                      # uncomment to pin a version
            cache_ttl_seconds=300,            # cache 5 min, avoids repeated API hits
            fallback=_SYSTEM_V2,              # SDK-level text fallback
        )

        # ── THE KEY LINE ──────────────────────────────────────────────────────
        # .get_langchain_prompt() is Langfuse's official bridge:
        #   - Converts Langfuse {{variable}} → LangChain {variable}
        #   - Returns list of (role, text) tuples for Chat prompts
        #   - Attach lf_prompt as metadata → Langfuse links traces to prompt version
        # ─────────────────────────────────────────────────────────────────────
        prompt = ChatPromptTemplate.from_messages(
            lf_prompt.get_langchain_prompt()   # list of message tuples, {{ }} -> { } auto-converted
        )
        prompt.metadata = {"langfuse_prompt": lf_prompt}  # links traces to this prompt version

        # Append the human turn (not stored in Langfuse system prompt)
        prompt.messages.append(("human", _HUMAN_TEMPLATE))  # type: ignore[attr-defined]

        logger.info(
            "✅ Loaded prompt from Langfuse — name=%s  version=%s",
            lf_prompt.name,
            lf_prompt.version,
        )

        return prompt.partial(
            format_instructions=pydantic_parser.get_format_instructions()
        )

    except Exception as exc:
        logger.warning(
            "⚠️  Langfuse prompt fetch failed (%s). Using local v2 fallback.", exc
        )
        return _build_local_prompt()


# ─────────────────────────────────────────────────────────────────────────────
# Module-level export — drop-in for the old hardcoded `expense_prompt`
# ─────────────────────────────────────────────────────────────────────────────
expense_prompt = get_expense_prompt()