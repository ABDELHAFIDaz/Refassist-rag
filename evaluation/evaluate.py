import json
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (AnswerCorrectness, Faithfulness,
                           LLMContextPrecisionWithReference, LLMContextRecall,
                           ResponseRelevancy)

from refassist_rag.chain import REFUSAL, chain
from refassist_rag.retriever import retrieve

FOLDER = Path(__file__).parent
questions = json.loads((FOLDER / "questions.json").read_text(encoding="utf-8"))

samples, refusals = [], []
for item in questions:
    question, truth = item["question"], item["ground_truth"]
    answer = chain.invoke(question)["answer"]
    if truth == REFUSAL:  # unanswerable: just check that it refused
        refusals.append(answer == REFUSAL)
        continue
    contexts = [d.page_content for d in retrieve(question)]
    samples.append({"user_input": question, "response": answer,
                    "reference": truth,
                    "retrieved_contexts": contexts or ["(nothing retrieved)"]})

print(f"Correct refusals: {sum(refusals)}/{len(refusals)}")

result = evaluate(
    dataset=EvaluationDataset.from_list(samples),
    metrics=[LLMContextPrecisionWithReference(), LLMContextRecall(),
             Faithfulness(), ResponseRelevancy(strictness=1),
             AnswerCorrectness()],
    llm=LangchainLLMWrapper(ChatGroq(model="openai/gpt-oss-120b", temperature=0)),
    embeddings=LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")),
    run_config=RunConfig(max_workers=1, timeout=180),
)

print(result)
result.to_pandas().to_csv(FOLDER / "results.csv", index=False)