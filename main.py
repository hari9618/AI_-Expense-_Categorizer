"""
main.py
Streamlit UI for the AI Expense Categorizer.
- LCEL chain: preprocess → prompt → Gemini 2.5 Flash → Pydantic parser
- Input validation before LLM call
- Langfuse tracing via CallbackHandler (v3 SDK)
"""

import os
import re
import uuid
import time
import streamlit as st
from dotenv import load_dotenv

# ── LangChain Imports ─────────────────────────────────────────────────────────
from langchain_core.runnables import RunnableSequence
from langchain_core.runnables import chain

load_dotenv()

from llm import get_llm
from prompt import expense_prompt          # fetched from Langfuse or local v2
from parser import pydantic_parser, ExpenseOutput

# ── Langfuse Imports (v3 SDK) ─────────────────────────────────────────────────
from langfuse import get_client
from langfuse.langchain import CallbackHandler

langfuse = get_client()
langfuse_handler = CallbackHandler()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ExpensiBot · AI Expense Categorizer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "chat_sessions"       not in st.session_state: st.session_state.chat_sessions       = []
if "active_session_id"   not in st.session_state: st.session_state.active_session_id   = None
if "current_messages"    not in st.session_state: st.session_state.current_messages    = []
if "input_value"         not in st.session_state: st.session_state.input_value         = ""


# ─────────────────────────────────────────────────────────────────────────────
# INPUT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
MIN_CHARS     = 3
MAX_CHARS     = 300
HAS_LETTER_RE = re.compile(r"[a-zA-Z\u0900-\u097F]")  # Latin + Devanagari (Hindi)
SPAM_RE       = re.compile(r"(.)\1{5,}")               # same char repeated 6+ times


def validate_expense_input(text: str) -> tuple[bool, str]:
    """
    Validate raw user input before sending to the LLM.
    Returns (True, "") if valid, (False, error_message) if not.
    """
    stripped = text.strip()

    if not stripped:
        return False, "⚠️ Please enter an expense description before classifying."

    if len(stripped) < MIN_CHARS:
        return False, (
            f"⚠️ Description is too short ({len(stripped)} chars). "
            f"Please provide at least {MIN_CHARS} characters."
        )

    if len(stripped) > MAX_CHARS:
        return False, (
            f"⚠️ Description is too long ({len(stripped)} chars). "
            f"Please keep it under {MAX_CHARS} characters."
        )

    # Reject pure numbers / symbols — must have at least one letter
    # Extended to cover Hinglish (Hindi script) since your traces show Hinglish inputs
    if not HAS_LETTER_RE.search(stripped):
        return False, (
            "⚠️ Description must contain at least one word. "
            "Numbers or symbols alone cannot be classified."
        )

    # Reject keyboard mash like "aaaaaaa" or "!!!!!!!!"
    if SPAM_RE.search(stripped):
        return False, (
            "⚠️ Description looks like random characters. "
            "Please describe your expense in plain language."
        )

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESS RUNNABLE
# ─────────────────────────────────────────────────────────────────────────────
@chain
def preprocess_input(inputs: dict) -> dict:
    """
    Sanitise and normalise the raw expense description.
    Input  : {"expense_description": <raw string>}
    Output : {"expense_description": <cleaned string>}
    """
    raw: str = inputs.get("expense_description", "")
    cleaned  = " ".join(raw.strip().split())
    if not cleaned:
        cleaned = "unspecified expense"
    return {"expense_description": cleaned[:500]}


# ─────────────────────────────────────────────────────────────────────────────
# LCEL CHAIN
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_chain() -> RunnableSequence:
    """
    Builds and caches the LCEL pipeline:
    preprocess_input → expense_prompt → llm → pydantic_parser
    """
    llm = get_llm()
    return RunnableSequence(
        preprocess_input | expense_prompt | llm | pydantic_parser
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFY  (with Langfuse tracing + retry)
# ─────────────────────────────────────────────────────────────────────────────
MAX_RETRIES      = 3
RETRY_BASE_DELAY = 2  # seconds


def classify_expense(description: str) -> ExpenseOutput:
    """
    Invoke LCEL chain with Langfuse tracing.
    Retry up to MAX_RETRIES times with exponential backoff.
    """
    expense_chain = build_chain()
    last_error    = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result: ExpenseOutput = expense_chain.invoke(
                {"expense_description": description},
                config={"callbacks": [langfuse_handler]},
            )
            langfuse.flush()
            return result

        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * (2 ** (attempt - 1)))

    raise last_error


# ─────────────────────────────────────────────────────────────────────────────
# SESSION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def save_session():
    if not st.session_state.current_messages:
        return
    session_id = st.session_state.active_session_id or str(uuid.uuid4())
    label      = st.session_state.current_messages[0]["description"][:40]
    for s in st.session_state.chat_sessions:
        if s["id"] == session_id:
            s["messages"] = list(st.session_state.current_messages)
            s["label"]    = label
            return
    st.session_state.chat_sessions.append({
        "id": session_id, "label": label,
        "messages": list(st.session_state.current_messages),
    })
    st.session_state.active_session_id = session_id


def start_new_chat():
    save_session()
    st.session_state.current_messages  = []
    st.session_state.active_session_id = str(uuid.uuid4())
    st.session_state.input_value       = ""


def load_session(session_id: str):
    for s in st.session_state.chat_sessions:
        if s["id"] == session_id:
            st.session_state.current_messages  = list(s["messages"])
            st.session_state.active_session_id = session_id
            st.session_state.input_value       = ""
            return


def delete_session(session_id: str):
    st.session_state.chat_sessions = [
        s for s in st.session_state.chat_sessions if s["id"] != session_id
    ]
    if st.session_state.active_session_id == session_id:
        st.session_state.current_messages  = []
        st.session_state.active_session_id = None


# ─────────────────────────────────────────────────────────────────────────────
# ICON HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def type_icon(expense_type: str) -> str:
    return {"Essential": "✅", "Non-Essential": "🟠", "Unclear": "❓"}.get(expense_type, "❓")

def category_icon(category: str) -> str:
    return {
        "Food & Dining": "🍽️", "Transportation": "🚗", "Utilities": "💡",
        "Healthcare": "🏥",  "Entertainment": "🎬", "Shopping": "🛒",
        "Travel": "✈️",      "Education": "📚",     "Personal Care": "💆",
        "Rent & Housing": "🏠", "Investments & Savings": "📈", "Miscellaneous": "📦",
    }.get(category, "💳")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💳 ExpensiBot")
    st.caption("Powered by Gemini 2.5 Flash · LangChain LCEL · Langfuse Tracing")
    st.divider()

    with st.expander(
        "🔑 API Key Settings",
        expanded=not bool(os.environ.get("GOOGLE_API_KEY"))
    ):
        api_key_input = st.text_input(
            "Google Gemini API Key", type="password", placeholder="AIza...",
            help="Stored only in this browser session — never written to disk.",
        )
        if api_key_input:
            os.environ["GOOGLE_API_KEY"] = api_key_input
            st.success("✅ Key set for this session.")
        elif os.environ.get("GOOGLE_API_KEY"):
            st.success("✅ API key loaded from .env")

    st.divider()

    with st.expander("🔭 Langfuse Tracing", expanded=False):
        lf_ok = bool(
            os.environ.get("LANGFUSE_PUBLIC_KEY")
            and os.environ.get("LANGFUSE_SECRET_KEY")
        )
        if lf_ok:
            st.success("✅ Langfuse connected — traces are being recorded.")
        else:
            st.warning(
                "⚠️ Langfuse keys not found in .env.\n\n"
                "Add `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and optionally "
                "`LANGFUSE_HOST` to your `.env` to enable tracing."
            )

    st.divider()

    if st.button("➕  New Chat", use_container_width=True, type="primary"):
        start_new_chat()
        st.rerun()

    st.divider()
    st.subheader("🗂️ Previous Chats")

    if not st.session_state.chat_sessions:
        st.caption("No previous chats yet.\nClassify an expense to begin!")
    else:
        for session in reversed(st.session_state.chat_sessions):
            is_active = session["id"] == st.session_state.active_session_id
            prefix    = "▶ " if is_active else ""
            col_load, col_del = st.columns([5, 1])
            with col_load:
                if st.button(
                    prefix + session["label"],
                    key=f"load_{session['id']}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                    help=f"{len(session['messages'])} classification(s) in this chat",
                ):
                    load_session(session["id"])
                    st.rerun()
            with col_del:
                if st.button("🗑", key=f"del_{session['id']}", help="Delete this chat"):
                    delete_session(session["id"])
                    st.rerun()

    st.divider()
    st.caption("📌 Innomatics Research Labs · GenAI Project")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────
st.title("💳 AI Expense Categorizer")
st.markdown(
    "Enter any expense in **plain English or Hinglish** — the AI will instantly "
    "classify it into a **category**, **spending type**, and explain its **confidence**."
)
st.divider()

st.subheader("📝 Describe Your Expense")

user_input = st.text_input(
    label="Expense Description",
    value=st.session_state.input_value,
    placeholder='e.g. "bought groceries", "Netflix subscription", "petrol dala"',
    label_visibility="collapsed",
    max_chars=MAX_CHARS,
)

# Live character counter
char_count = len(user_input.strip())
if char_count > 0:
    if char_count > MAX_CHARS:
        color = "red"
    elif char_count < MIN_CHARS:
        color = "orange"
    else:
        color = "green"
    st.caption(f":{color}[{char_count} / {MAX_CHARS} characters]")

col_classify, col_clear, col_hint = st.columns([2, 1, 5])

with col_classify:
    classify_btn = st.button("🔍 Classify Expense", type="primary", use_container_width=True)
with col_clear:
    if st.button("🗑 Clear", use_container_width=True):
        st.session_state.input_value = ""
        st.rerun()
with col_hint:
    st.caption(
        "💡 Try: *'Ola se office gaya'*, *'paid WiFi bill'*, "
        "*'bought AirPods'*, *'dinner at a fancy restaurant'*"
    )

# ── Run Classification ────────────────────────────────────────────────────────
if classify_btn:

    is_valid, validation_error = validate_expense_input(user_input)

    if not is_valid:
        st.warning(validation_error)

    elif not os.environ.get("GOOGLE_API_KEY"):
        st.error("🔑 No API key found. Open **API Key Settings** in the sidebar.", icon="🚨")

    else:
        description = " ".join(user_input.strip().split())

        with st.spinner("🤖 Classifying with Gemini 2.5 Flash…"):
            try:
                if not st.session_state.active_session_id:
                    st.session_state.active_session_id = str(uuid.uuid4())

                result: ExpenseOutput = classify_expense(description)

                st.session_state.current_messages.append({
                    "description": description,
                    "result":      result,
                })
                save_session()
                st.session_state.input_value = ""
                st.success("✅ Expense classified successfully!", icon="✅")

            except Exception as e:
                st.error(
                    f"❌ Classification failed after {MAX_RETRIES} attempts:\n\n`{e}`",
                    icon="🚨",
                )

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SESSION SUMMARY + RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.current_messages:
    total               = len(st.session_state.current_messages)
    essential_count     = sum(1 for m in st.session_state.current_messages if m["result"].expense_type == "Essential")
    non_essential_count = sum(1 for m in st.session_state.current_messages if m["result"].expense_type == "Non-Essential")
    unclear_count       = total - essential_count - non_essential_count

    st.subheader("📊 Session Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🧾 Total Classified", total)
    m2.metric("✅ Essential",         essential_count)
    m3.metric("🟠 Non-Essential",     non_essential_count)
    m4.metric("❓ Unclear",           unclear_count)

    st.divider()
    st.subheader("📋 Classification Results")

    for idx, msg in enumerate(reversed(st.session_state.current_messages)):
        desc                  = msg["description"]
        result: ExpenseOutput = msg["result"]
        num                   = total - idx
        c_icon                = category_icon(result.expense_category)
        t_icon                = type_icon(result.expense_type)

        with st.container(border=True):
            col_num, col_desc = st.columns([1, 9])
            with col_num:
                st.markdown(f"**`#{num}`**")
            with col_desc:
                st.markdown(f"**🧾 {desc}**")

            col_cat, col_type, col_conf = st.columns([2, 2, 4])

            with col_cat:
                st.markdown("**Category**")
                st.info(f"{c_icon}  {result.expense_category}")

            with col_type:
                st.markdown("**Expense Type**")
                if result.expense_type == "Essential":
                    st.success(f"{t_icon}  Essential")
                elif result.expense_type == "Non-Essential":
                    st.warning(f"{t_icon}  Non-Essential")
                else:
                    st.error(f"{t_icon}  Unclear")

            with col_conf:
                st.markdown("**Confidence Note**")
                st.info(f"💡 {result.confidence_note}")

# ── Empty State ───────────────────────────────────────────────────────────────
else:
    st.subheader("🚀 Quick Examples — Click to Try")
    st.caption("Select any example below to auto-fill the input box above.")

    examples = [
        ("🛒", "bought groceries at DMart"),
        ("💡", "paid monthly electricity bill"),
        ("🎬", "Netflix subscription renewed"),
        ("🚗", "Ola se office gaya"),
        ("📱", "bought new iPhone 16 Pro"),
        ("❓", "paid bill"),
        ("🏥", "doctor consultation fee"),
        ("🍽️", "dinner at a fancy restaurant with friends"),
    ]

    col_a, col_b = st.columns(2)
    for i, (icon, example) in enumerate(examples):
        col = col_a if i % 2 == 0 else col_b
        with col:
            if st.button(f"{icon}  {example}", key=f"eg_{i}", use_container_width=True):
                st.session_state.input_value = example
                st.rerun()