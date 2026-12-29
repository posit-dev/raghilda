"""Query-time scoring for retrieved passages."""

from collections.abc import Callable, Sequence
from typing import TypeAlias

__all__ = ["Reranker", "RerankerSentenceTransformers"]

Reranker: TypeAlias = Callable[[str, list[str]], Sequence[float]]
"""A callable returning one score per passage, in input order. Higher scores win."""


class RerankerSentenceTransformers:
    """Score query and passage pairs with a local cross-encoder.

    Install `raghilda[sentence-transformers]` to use this reranker. Create it
    once and pass it to `store.retrieve(query, reranker=reranker)` across
    queries. It loads the model on construction
    and returns one score per passage, in input order. Higher scores rank first.

    Parameters
    ----------
    model
        A Hugging Face model name or local directory for a Sentence Transformers
        cross-encoder that produces a single score per pair.
    device
        Device for inference, such as `"cpu"`, `"cuda"` or `"mps"`. By default
        Sentence Transformers chooses a device.
    batch_size
        Number of query and passage pairs to score at a time.

    Examples
    --------
    ```{python}
    #| eval: false
    from raghilda.reranker import RerankerSentenceTransformers

    reranker = RerankerSentenceTransformers()
    passages = ["Invoice due today.", "We ordered 40 latches."]
    scores = reranker("What is on order?", passages)
    ```
    """

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model, device=device)
        self.batch_size = batch_size

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]
