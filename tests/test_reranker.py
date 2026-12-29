import pytest


def test_cross_encoder_scores_passages_in_input_order(monkeypatch):
    from raghilda.reranker import RerankerSentenceTransformers

    sentence_transformers = pytest.importorskip("sentence_transformers")

    class CrossEncoder:
        def __init__(self, model, device):
            assert (model, device) == ("my-model", "cpu")

        def predict(self, pairs, **kwargs):
            return [float(query in passage) for query, passage in pairs]

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", CrossEncoder)
    score = RerankerSentenceTransformers(model="my-model", device="cpu")

    assert score("latch", ["hinge", "latch quote"]) == [0.0, 1.0]
    assert score("latch", []) == []
