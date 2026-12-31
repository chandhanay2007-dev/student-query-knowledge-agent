"""Core retrieval and analytics engine for the Student Query Knowledge Agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REQUIRED_COLUMNS = {"faq_id", "category", "question", "answer", "tags"}


@dataclass
class QueryMatch:
    """Represents a single retrieved FAQ match and its relevance breakdown."""

    faq_id: str
    category: str
    question: str
    answer: str
    tags: str
    score: float
    keyword_overlap: float


class StudentKnowledgeAgent:
    """Local TF-IDF + cosine similarity knowledge agent for student queries."""

    def __init__(self, kb_df: pd.DataFrame) -> None:
        self.kb_df = self._validate_and_clean(kb_df)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._corpus = self._build_corpus(self.kb_df)
        self._matrix = (
            self.vectorizer.fit_transform(self._corpus)
            if not self.kb_df.empty
            else None
        )

    @staticmethod
    def _validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Knowledge base missing required columns: {sorted(missing)}")

        cleaned = df.copy()
        for col in ["faq_id", "category", "question", "answer", "tags"]:
            cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()
        cleaned = cleaned[cleaned["question"] != ""].reset_index(drop=True)
        return cleaned

    @staticmethod
    def _build_corpus(df: pd.DataFrame) -> list[str]:
        # Weight question and tags slightly higher than answer text for sharper intent matching.
        return (
            df["question"]
            + " "
            + df["question"]
            + " "
            + df["tags"].str.replace(",", " ", regex=False)
            + " "
            + df["category"]
            + " "
            + df["answer"]
        ).tolist()

    @property
    def categories(self) -> list[str]:
        if self.kb_df.empty:
            return []
        return sorted(self.kb_df["category"].unique().tolist())

    @staticmethod
    def _keyword_overlap(query: str, row_text: str) -> float:
        q_tokens = {t.lower() for t in query.split() if len(t) > 2}
        if not q_tokens:
            return 0.0
        r_tokens = {t.lower() for t in row_text.split() if len(t) > 2}
        return len(q_tokens & r_tokens) / len(q_tokens)

    def search(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
        min_score: float = 0.0,
    ) -> list[QueryMatch]:
        """Retrieve top-K matching FAQs for a student query."""
        query = (query or "").strip()
        if not query or self.kb_df.empty or self._matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self._matrix).ravel()

        if category and category != "All":
            mask = (self.kb_df["category"] == category).to_numpy()
        else:
            mask = np.ones(len(self.kb_df), dtype=bool)

        candidate_indices = np.where(mask)[0]
        if len(candidate_indices) == 0:
            return []

        # Blend cosine similarity with a small lexical tag/question overlap boost.
        scored: list[tuple[int, float, float]] = []
        for idx in candidate_indices:
            row = self.kb_df.iloc[idx]
            combined_text = f"{row['question']} {row['tags']} {row['answer']}"
            overlap = self._keyword_overlap(query, combined_text)
            blended = float(0.88 * sims[idx] + 0.12 * overlap)
            if blended >= min_score:
                scored.append((int(idx), blended, float(overlap)))

        scored.sort(key=lambda item: item[1], reverse=True)
        matches: list[QueryMatch] = []
        for idx, score, overlap in scored[:top_k]:
            row = self.kb_df.iloc[idx]
            matches.append(
                QueryMatch(
                    faq_id=row["faq_id"],
                    category=row["category"],
                    question=row["question"],
                    answer=row["answer"],
                    tags=row["tags"],
                    score=round(min(score, 1.0), 4),
                    keyword_overlap=round(overlap, 4),
                )
            )
        return matches

    def add_entry(
        self,
        category: str,
        question: str,
        answer: str,
        tags: str = "",
    ) -> "StudentKnowledgeAgent":
        """Return a new agent instance with an additional FAQ entry appended."""
        next_num = len(self.kb_df) + 1
        new_row = pd.DataFrame(
            [
                {
                    "faq_id": f"FAQ{next_num:03d}",
                    "category": category.strip() or "General",
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "tags": tags.strip(),
                }
            ]
        )
        updated_df = pd.concat([self.kb_df, new_row], ignore_index=True)
        return StudentKnowledgeAgent(updated_df)


def load_knowledge_base(csv_path: str | Path) -> pd.DataFrame:
    """Load FAQ CSV from disk."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {path}")
    return pd.read_csv(path)


def summarize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Return FAQ counts by category for dashboard charts."""
    if df.empty:
        return pd.DataFrame(columns=["category", "count"])
    return (
        df.groupby("category", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
    )


def format_query_log(logs: Iterable[dict]) -> pd.DataFrame:
    """Normalize session query logs into a DataFrame."""
    rows = list(logs)
    if not rows:
        return pd.DataFrame(
            columns=["timestamp", "query", "category_filter", "top_score", "status"]
        )
    return pd.DataFrame(rows)
