"""
quiz_generator.py
------------------
Bonus feature: generate multiple-choice quizzes from the ingested study material,
and auto-grade the user's answers.

Approach: pull a handful of random-ish chunks from the vector store (via a broad
query), ask the LLM to produce structured JSON quiz questions, parse and validate it.
"""

import json
import re
from typing import List, Dict
from rag_engine import RAGEngine


class QuizGenerator:
    def __init__(self, rag_engine: RAGEngine):
        self.rag = rag_engine

    def generate_quiz(self, topic: str, num_questions: int = 5) -> List[Dict]:
        """
        Generate `num_questions` MCQs grounded in the ingested documents about `topic`.
        Returns a list of dicts: {question, options: [..], correct_index, explanation}
        """
        # pull relevant context chunks for the topic
        docs = self.rag.retrieve(topic, k=6)
        if not docs:
            return []

        context = "\n\n".join(d.page_content for d in docs)

        prompt = f"""You are a quiz-generating assistant. Based ONLY on the study material
below, create exactly {num_questions} multiple-choice questions to test understanding
of "{topic}".

Study material:
{context}

Respond with ONLY valid JSON (no markdown fences, no preamble), in this exact format:
[
  {{
    "question": "...",
    "options": ["...", "...", "...", "..."],
    "correct_index": 0,
    "explanation": "..."
  }}
]

Rules:
- Exactly 4 options per question.
- correct_index is 0-based index into options.
- Questions must be answerable strictly from the given material.
- Keep explanations to 1-2 sentences.
"""

        response = self.rag.llm.invoke(prompt)
        raw = response.content.strip()

        # strip accidental markdown fences if the model adds them
        raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()

        try:
            quiz = json.loads(raw)
        except json.JSONDecodeError:
            # attempt to salvage the JSON array substring
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                quiz = json.loads(match.group(0))
            else:
                raise ValueError("Could not parse quiz JSON from model output.")

        # basic validation
        validated = []
        for q in quiz:
            if (
                isinstance(q.get("options"), list)
                and len(q["options"]) == 4
                and isinstance(q.get("correct_index"), int)
                and 0 <= q["correct_index"] < 4
            ):
                validated.append(q)

        return validated

    @staticmethod
    def grade(quiz: List[Dict], user_answers: List[int]) -> Dict:
        """
        Auto-grade: compare user_answers (list of selected option indices) against
        correct_index in each quiz question.
        """
        total = len(quiz)
        correct = 0
        breakdown = []

        for i, q in enumerate(quiz):
            user_ans = user_answers[i] if i < len(user_answers) else None
            is_correct = user_ans == q["correct_index"]
            if is_correct:
                correct += 1
            breakdown.append({
                "question": q["question"],
                "your_answer": q["options"][user_ans] if user_ans is not None else "No answer",
                "correct_answer": q["options"][q["correct_index"]],
                "is_correct": is_correct,
                "explanation": q.get("explanation", ""),
            })

        score_pct = round((correct / total) * 100, 1) if total > 0 else 0.0

        return {
            "score": correct,
            "total": total,
            "percentage": score_pct,
            "breakdown": breakdown,
        }
