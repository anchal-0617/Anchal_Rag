from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="llama3.2:3b")

def generate_answer(question, chunks):
    context = "\n\n".join([str(chunk) for chunk in chunks])

    prompt = f"""
You are AskMyDocs, an AI document assistant.

Use ONLY the context given below.
If the answer is not present in the context, say:
"I could not find this information in the uploaded document."

Do not make your own answer.
Do not give unrelated information.
Give a clear and short answer.

Context:
{context}

Question:
{question}

Final Answer:
"""

    return llm.invoke(prompt)