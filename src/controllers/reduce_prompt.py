# summarizer/reduce_prompt.py
from langchain.prompts import PromptTemplate

reduce_prompt = PromptTemplate(
    input_variables=["text"],
    template="""
You will receive multiple summaries.
Combine them into a clear, well-structured final summary.

Use bullet points if possible.

SUMMARIES:
{text}

FINAL SUMMARY:
"""
)
