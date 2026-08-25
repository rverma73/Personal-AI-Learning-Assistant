"""
evaluate.py
------------
Evaluates the RAG pipeline's quality using RAGAS metrics:

  - faithfulness       : does the generated answer stick to the retrieved context
                          (i.e. is it NOT hallucinating)?
  - answer_relevancy    : is the answer actually relevant to the question asked?
  - context_precision   : how much of the retrieved context is actually useful/relevant?
  - context_recall      : did retrieval pull in the chunks needed to answer correctly?
                          (requires ground_truth)

RAGAS uses an LLM-as-judge internally to score these metrics, so this script wires
RAGAS up to use the same Groq LLM + local embeddings as the main app (instead of
RAGAS's OpenAI default), so no extra API key/provider is needed.

Usage:
    1. Make sure you've already ingested the relevant documents into the vector
       store via the Streamlit app (or ingest them here directly - see main()).
    2. Edit eval/test_questions.json with questions relevant to YOUR ingested docs.
    3. Run: python evaluate.py
"""

import os
import json
import sys
import time
import argparse
from pathlib import Path

from dotenv import load_dotenv
from datasets import Dataset

from ragas import evaluate, RunConfig
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from rag_engine import RAGEngine

load_dotenv()

TEST_SET_PATH = Path(__file__).parent / "eval" / "test_questions.json"


def build_ragas_dataset(engine: RAGEngine, test_cases: list, delay_seconds: float = 1.0) -> Dataset:
    """
    Run each test question through the actual RAG pipeline (retrieve + generate)
    and assemble the question/answer/contexts/ground_truth rows RAGAS expects.

    A small delay between questions helps avoid bursting Groq's free-tier rate
    limit before we even get to the RAGAS scoring stage.
    """
    questions, answers, contexts_list, ground_truths = [], [], [], []

    for i, case in enumerate(test_cases):
        question = case["question"]
        ground_truth = case.get("ground_truth", "")

        retrieved_docs = engine.retrieve(question, k=4)
        result = engine.answer_question(question, k=4)

        questions.append(question)
        answers.append(result["answer"])
        contexts_list.append([doc.page_content for doc in retrieved_docs])
        ground_truths.append(ground_truth)

        print(f"  [{i+1}/{len(test_cases)}] generated answer for: {question[:60]}...")
        if i < len(test_cases) - 1:
            time.sleep(delay_seconds)

    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with RAGAS.")
    parser.add_argument(
        "--num-questions", type=int, default=5,
        help="How many test questions to evaluate (default: 5, to stay within free-tier rate limits). "
             "Increase once you confirm this runs reliably."
    )
    args = parser.parse_args()

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("ERROR: GROQ_API_KEY not found. Set it in your .env file.")
        sys.exit(1)

    if not TEST_SET_PATH.exists():
        print(f"ERROR: Test question set not found at {TEST_SET_PATH}")
        sys.exit(1)

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    test_cases = test_cases[:args.num_questions]
    print(f"Loaded {len(test_cases)} test questions from {TEST_SET_PATH.name} "
          f"(use --num-questions to change this)")

    engine = RAGEngine(groq_api_key=groq_api_key)

    if engine.doc_count() == 0:
        print(
            "WARNING: No documents found in the vector store. "
            "Ingest your notes first (via the Streamlit app, or add an "
            "engine.ingest_file(...) call here) before running evaluation."
        )
        sys.exit(1)

    print(f"Vector store has {engine.doc_count()} chunks. Running RAG pipeline on test questions...")
    dataset = build_ragas_dataset(engine, test_cases)

    # Wire RAGAS to use the same Groq LLM + local embeddings as the app itself,
    # instead of RAGAS's default (which expects an OpenAI key).
    ragas_llm = LangchainLLMWrapper(engine.llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(engine.embeddings)

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    # Groq's free tier has fairly tight rate limits. max_workers=1 makes RAGAS call
    # the judge-LLM sequentially instead of firing a burst of concurrent requests,
    # which is what was causing widespread TimeoutErrors (and a downstream crash
    # when RAGAS tries to parse traces for jobs that never completed).
    run_config = RunConfig(
        timeout=300,
        max_retries=5,
        max_wait=90,
        max_workers=1,
    )

    print("Running RAGAS evaluation sequentially (slower, but reliable on a free-tier API key)...")
    print(f"Expect roughly {len(test_cases) * 4 * 8}-{len(test_cases) * 4 * 15} seconds for {len(test_cases)} questions.")

    try:
        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            run_config=run_config,
        )
    except KeyError as e:
        print(
            "\nERROR: RAGAS crashed while parsing traces, which usually means one or "
            "more judge-LLM calls failed even after retries (rate limiting or "
            "network issues). Try:\n"
            "  1. `pip install --upgrade ragas` (this parsing bug was fixed upstream)\n"
            "  2. Re-run with fewer questions: `python evaluate.py --num-questions 3`\n"
            "  3. Wait a minute for your Groq rate limit to reset, then retry\n"
        )
        sys.exit(1)

    df = results.to_pandas()

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nOverall averages across {len(test_cases)} questions:")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in df.columns:
            print(f"  {metric:20s}: {df[metric].mean():.3f}")

    out_path = Path(__file__).parent / "eval" / "results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nPer-question breakdown saved to {out_path}")


if __name__ == "__main__":
    main()
