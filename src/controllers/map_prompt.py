from langchain.prompts import PromptTemplate

map_prompt = PromptTemplate(
    input_variables=["text"],
    template="""
You are an expert summarizer.

Summarize the following chunk focusing on key ideas only.

TEXT:
{text}

CHUNK SUMMARY:
"""
)