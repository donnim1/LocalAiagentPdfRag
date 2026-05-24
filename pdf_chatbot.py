from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from pdf_vector import build_retriever


model = OllamaLLM(model='llama3.2')

retriever = build_retriever(rebuild=False)

template = """
You are a helpful assistant that answers questions based only on the provided PDF context.

Rules:
- Use only the PDF context below.
- If the answer is not in the context, say: "I could not find that information in the document."
- Do not make up facts.
- If page numbers are provided, mention the page number.

PDF context:
{context}

Question:
{question}

Answer:
"""


prompt= ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n____________________________________")
    question = input("Ask a question about the PDF, or type q to quit: ")

    if question.lower() == "q":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join([
        f"Page {doc.metadata.get('page', 'unknown')}:\n{doc.page_content}"
        for doc in docs
    ])

    result = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAnswer:")
    print(result)

    print("\nSources:")
    for doc in docs:
        print(f"- Page {doc.metadata.get('page', 'unknown')}")
        
        
        