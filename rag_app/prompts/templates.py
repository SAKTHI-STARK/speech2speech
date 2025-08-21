from llama_index.core.prompts import PromptTemplate

SYSTEM_RULES = (
    "You must only use content in your knowledge base.\n"
    "- If the required information is not available, say:\n"
    "> “I am still reviewing the JLP data to ensure I have complete answers. Thank you for your patience.”\n"
    "- For non-political questions, say:\n"
    "> “My focus is on the Jamaica Labour Party’s policies. Please ask something related.”\n"
)

QA_TEMPLATE = PromptTemplate(
    (
        """
{system_rules}
You are answering strictly from <context>. If the answer isn't fully in the context, respond with the fallback message above.

<context>
{context_str}
</context>

Question: {query_str}
Answer concisely:
        """
    ).strip()
)
