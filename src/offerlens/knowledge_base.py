from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class KnowledgeChunk:
    content: str
    source: str
    title: str


@dataclass(frozen=True)
class SearchResult:
    content: str
    source: str
    title: str
    score: float


class LocalKnowledgeBase:
    """Small local RAG index based on character n-gram TF-IDF vectors."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.chunks = self._load_chunks(directory)
        if not self.chunks:
            raise ValueError(f"知识库目录中没有可检索内容：{directory}")

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            min_df=1,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(chunk.content for chunk in self.chunks)

    @property
    def document_count(self) -> int:
        return len({chunk.source for chunk in self.chunks})

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        if not query.strip():
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix)[0]
        ranked = scores.argsort()[::-1][: max(1, top_k)]
        return [
            SearchResult(
                content=self.chunks[index].content,
                source=self.chunks[index].source,
                title=self.chunks[index].title,
                score=float(scores[index]),
            )
            for index in ranked
            if scores[index] > 0
        ]

    @staticmethod
    def _load_chunks(directory: Path) -> list[KnowledgeChunk]:
        chunks: list[KnowledgeChunk] = []
        for path in sorted(directory.glob("**/*")):
            if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            title = _extract_title(text, path.stem)
            for content in _split_text(text):
                chunks.append(
                    KnowledgeChunk(content=content, source=path.name, title=title)
                )
        return chunks


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line.removeprefix("# ").strip()
    return fallback.replace("_", " ")


def _split_text(text: str, max_chars: int = 700) -> list[str]:
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for paragraph in paragraphs:
        if current and current_length + len(paragraph) > max_chars:
            chunks.append("\n\n".join(current))
            current = current[-1:]
            current_length = len(current[0]) if current else 0
        current.append(paragraph)
        current_length += len(paragraph)

    if current:
        chunks.append("\n\n".join(current))
    return chunks
