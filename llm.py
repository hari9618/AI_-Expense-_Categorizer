"""
llm.py
LLM configuration for the Expense Categorizer.
Uses Google Gemini 2.5 Flash via LangChain's ChatGoogleGenerativeAI wrapper.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm() -> ChatGoogleGenerativeAI:

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. "
            "Add it to your .env file or Streamlit secrets (secrets.toml)."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.2,        # low temp → consistent, deterministic classification
        max_output_tokens=512,  # output is compact JSON, 512 is more than enough
    )
    return llm