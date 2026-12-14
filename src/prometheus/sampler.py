import torch
from torch import Tensor


class Sampler:
    """Chooses the next token from the logits of the last position.

    temperature 0 always takes the most likely token. Above 0, the choice is random:
    top_k keeps the k most likely tokens, then top_p keeps the smallest group of them
    whose probabilities add up to at least p. None turns a filter off.
    """

    def __init__(
        self,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> None:
        if temperature < 0:
            raise ValueError(f"temperature must be 0 or more, got {temperature}")
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be 1 or more, got {top_k}")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError(f"top_p must be above 0 and at most 1, got {top_p}")

        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.seed = seed
        self.generator: torch.Generator | None = None

    def sample(self, logits: Tensor) -> Tensor:
        # logits: (batch, vocab_size) -> (batch, 1), ready to append to the ids
        if self.temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)

        if self.generator is None:  # created here because it must be on the logits' device
            self.generator = torch.Generator(logits.device)
            if self.seed is None:
                self.generator.seed()
            else:
                self.generator.manual_seed(self.seed)

        return torch.multinomial(self.probabilities(logits), 1, generator=self.generator)

    def probabilities(self, logits: Tensor) -> Tensor:
        """The distribution to draw from (temperature above 0): (batch, vocab_size)."""
        logits = logits.float() / self.temperature  # low: sharper, high: flatter

        if self.top_k is not None:
            k = min(self.top_k, logits.shape[-1])
            smallest_kept = torch.topk(logits, k).values[..., -1:]
            logits = logits.masked_fill(logits < smallest_kept, float("-inf"))

        if self.top_p is not None:
            sorted_logits, order = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            # Remove a token if those before it already reach top_p; the first one always stays
            before = torch.cumsum(probs, dim=-1) - probs
            remove = before >= self.top_p
            remove[..., 0] = False
            logits = logits.masked_fill(remove.scatter(-1, order, remove), float("-inf"))

        return torch.softmax(logits, dim=-1)
