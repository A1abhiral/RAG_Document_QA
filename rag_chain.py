from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage


def create_rag_chain(vectorstore):

    model = ChatOllama(
        model="llama3.2:3b ",
        temperature=0,
        num_predict=300
    )


    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}   
    )

  
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)


    def rag_pipeline(question: str):

        docs = retriever.invoke(question)

        print("\n Retrieved context preview:")
        for i, d in enumerate(docs):
            print(f"[{i+1}] {d.page_content[:150]}...\n")

        context = format_docs(docs)

        context = context[:2500]

        full_prompt = f"""
You are an expert academic assistant.

Use ONLY the context below.

If the answer is not in the context, say:
"I don't have enough information in the provided documents."

IMPORTANT:
- Do NOT show reasoning or thinking steps
- Answer directly

---

CONTEXT:
{context}

---

QUESTION:
{question}

---

INSTRUCTIONS:
- Give clear explanation
- Use bullet points if needed
- Be exam focused
- Do NOT repeat context
- Be precise

ANSWER:
"""

       
        response = model.invoke([HumanMessage(content=full_prompt)])

        answer = response.content if response and response.content else \
            " No response generated. Try reducing context size or changing model."

        return {
            "answer": answer,
            "source_documents": docs
        }

    return rag_pipeline