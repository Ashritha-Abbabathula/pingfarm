"""The same answering job as pingfarm/generation.py, built with LangChain.

Three pieces, each a normal LangChain building block:

  PingFarmRetriever  : wraps PingFarm's own retriever (FAISS + reranker + language balance) as a LangChain `BaseRetriever`.
  CitedAnswer        : a typed (Pydantic) answer the model must fill in: text, which passages it used, enough evidence?
  build_rag_chain    : retriever -> prompt template -> Gemini with structured output, as one runnable chain.

`LangChainAnswerer` has the same `.answer(question, hits, context)` method as the hand-built answerers, so it drops into the
agent unchanged and the SAME dose guard runs on its output. That makes a fair comparison possible
(`python -m pingfarm.evalkit.answer_eval --answerer langchain`): same retrieval, same gate, only the generation differs.
"""
import os
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from .generation import SYSTEM_PROMPT, Answer, dose_guard, sources_from
from .rag.search import Hit

NOT_SURE = ("I am not sure about this one, and I do not want to guess. Please ask your local agriculture "
            "officer or Krishi Vigyan Kendra.")


class CitedAnswer(BaseModel):
    """What the model must return. A typed answer is easier to check than free text."""

    answer: str = Field(description="Short reply in the farmer's language, using ONLY the numbered passages, with [n] after each fact.")
    cited_passages: list[int] = Field(default_factory=list, description="1-based numbers of the passages the answer actually used.")
    sufficient_evidence: bool = Field(description="False if the passages do not answer the question (then say you are not sure).")


class PingFarmRetriever(BaseRetriever):
    """PingFarm's retriever as a LangChain retriever, so it can sit in any LangChain chain."""

    retriever: Any            # pingfarm.rag.search.Retriever
    k: int = 3
    rerank: bool = True
    balance_languages: bool = True

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.retriever.search(query, mode="dense", k=self.k, rerank=self.rerank, balance_languages=self.balance_languages)
        return [Document(page_content=h.chunk.text,
                         metadata={"doc_id": h.chunk.doc_id, "title": h.chunk.title, "url": h.chunk.url, "score": h.score})
                for h in hits]


PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Passages:\n{passages}\n\n{extra}Farmer's question: {question}"),
])


def format_passages(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {' '.join(d.page_content.split())}" for i, d in enumerate(docs, 1))


def make_llm(model: str | None = None):
    """Gemini through LangChain. Same free key and the same model list as the hand-built answerer."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    names = model or os.environ.get("PINGFARM_GEMINI_MODEL", "gemini-3.8-flash")
    return ChatGoogleGenerativeAI(model=names.split(",")[0].strip(), google_api_key=os.environ.get("GEMINI_API_KEY", ""),
                                  temperature=0, max_output_tokens=1500, timeout=30, max_retries=1)


def build_rag_chain(retriever: PingFarmRetriever, llm=None):
    """retriever -> prompt -> model with structured output. Input: a question string. Output: a CitedAnswer."""
    structured = (llm or make_llm()).with_structured_output(CitedAnswer)

    def gather(question: str) -> dict:
        docs = retriever.invoke(question)
        return {"passages": format_passages(docs), "extra": "", "question": question}

    return RunnableLambda(gather) | PROMPT | structured


class LangChainAnswerer:
    """Same interface as GeminiAnswerer / ClaudeAnswerer, written with a LangChain prompt and typed output."""

    def __init__(self, llm=None):
        self.chain = PROMPT | (llm or make_llm()).with_structured_output(CitedAnswer)

    def answer(self, question: str, hits: list[Hit], context: str = "") -> Answer:
        docs = [Document(page_content=h.chunk.text) for h in hits]
        extra = f"Extra facts (weather/prices):\n{context}\n\n" if context else ""
        out: CitedAnswer = self.chain.invoke({"passages": format_passages(docs), "extra": extra, "question": question})
        text = out.answer.strip()
        if not out.sufficient_evidence or not text:
            return Answer(NOT_SURE, sources_from(hits), False)
        safe, triggered = dose_guard(text, [h.chunk.text for h in hits] + [context])  # the same guard as every other answerer
        return Answer(safe, sources_from(hits), triggered)
