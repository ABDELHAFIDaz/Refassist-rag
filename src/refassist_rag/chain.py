from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq

from .chunking import format_source
from .retriever import retrieve

load_dotenv()

REFUSAL = "I cannot answer this from the FIFA World Cup 26 regulations."

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer using only the context. If the context is not enough, "
     "reply exactly: {refusal}"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
]).partial(refusal=REFUSAL)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


generate = (
    {
        "context": RunnableLambda(lambda x: format_docs(x["docs"])),
        "question": RunnableLambda(lambda x: x["question"]),
    }
    | prompt | llm | StrOutputParser()
)


def respond(x):
    if not x["docs"]:  # nothing passed the threshold: no LLM call
        return {"answer": REFUSAL, "sources": []}
    answer = generate.invoke(x).strip()
    if REFUSAL in answer:
        return {"answer": REFUSAL, "sources": []}
    sources = list(dict.fromkeys(format_source(d.metadata) for d in x["docs"]))
    return {"answer": answer, "sources": sources}


chain = (
    {"docs": RunnableLambda(retrieve), "question": RunnablePassthrough()}
    | RunnableLambda(respond)
)