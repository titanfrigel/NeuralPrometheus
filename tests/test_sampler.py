import pytest
import torch
from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from prometheus.sampler import Sampler


def _logits(batch: int = 4, vocab_size: int = 1000) -> torch.Tensor:
    return torch.randn(batch, vocab_size, generator=torch.Generator().manual_seed(0)) * 3


def test_zero_temperature_takes_the_most_likely_token() -> None:
    logits = _logits()
    assert torch.equal(Sampler().sample(logits), logits.argmax(-1, keepdim=True))


@pytest.mark.parametrize("temperature", [0.2, 1.0, 1.7])
@pytest.mark.parametrize("top_k", [None, 1, 50, 5000])
@pytest.mark.parametrize("top_p", [None, 0.01, 0.5, 0.9])
def test_probabilities_match_transformers(
    temperature: float, top_k: int | None, top_p: float | None
) -> None:
    logits = _logits()
    expected = TemperatureLogitsWarper(temperature)(None, logits)
    if top_k is not None:
        expected = TopKLogitsWarper(top_k)(None, expected)
    if top_p is not None:
        expected = TopPLogitsWarper(top_p)(None, expected)

    actual = Sampler(temperature, top_k, top_p).probabilities(logits)

    torch.testing.assert_close(actual, torch.softmax(expected, dim=-1))


def test_sampling_follows_the_probabilities() -> None:
    logits = torch.tensor([[0.6, 0.3, 0.1]]).log().expand(100_000, -1)
    ids = Sampler(temperature=1.0, seed=0).sample(logits)

    assert ids.shape == (100_000, 1)
    frequencies = torch.bincount(ids.flatten(), minlength=3) / 100_000
    torch.testing.assert_close(frequencies, torch.tensor([0.6, 0.3, 0.1]), atol=0.01, rtol=0)


def test_same_seed_gives_the_same_tokens() -> None:
    logits = _logits()
    first, second = Sampler(1.0, seed=7), Sampler(1.0, seed=7)
    draws = [first.sample(logits) for _ in range(5)]

    assert all(torch.equal(draw, second.sample(logits)) for draw in draws)
    assert any(not torch.equal(draws[0], draw) for draw in draws[1:])


@pytest.mark.parametrize(
    "options", [{"temperature": -1}, {"top_k": 0}, {"top_p": 0}, {"top_p": 1.1}]
)
def test_rejects_invalid_options(options: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=next(iter(options))):
        Sampler(**options)
