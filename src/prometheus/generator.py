import torch
from torch import nn, Tensor
from prometheus.model_config import ModelConfig, load_model_config
from prometheus.model import Model
from prometheus.sampler import Sampler
from prometheus.tokenizer import Tokenizer
from prometheus.tokenizer_data import load_tokenizer_data
from safetensors.torch import load_model

class MyLLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.model = Model(config)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)

class Generator():
    def __init__(self, path: str) -> None:
        model_config = load_model_config(f"{path}/config.json")

        self.llm = MyLLM(model_config)

        tokenizer_data = load_tokenizer_data(f"{path}/tokenizer.json")

        self.tokenizer = Tokenizer(tokenizer_data)

        load_model(self.llm, f"{path}/model.safetensors")

    def generate(self, prompt: str, max_new_tokens: int = 100) -> str:
        input_tokens = self.tokenizer.encode(prompt)

        tokens = torch.tensor([input_tokens]) # (1, number of tokens)

        sampler = Sampler(temperature=0.8, top_k=50, top_p=0.9)

        end_tokens = {self.tokenizer.special_tokens["<|endoftext|>"], self.tokenizer.special_tokens["<|im_end|>"]}

        with torch.inference_mode():
            for _ in range(max_new_tokens):
                logits = self.llm(tokens) # (1, number of tokens, vocab_size)

                next_token = sampler.sample(logits[:, -1])

                if next_token.item() in end_tokens:
                    break

                tokens = torch.cat([tokens, next_token], dim=1)

        output = self.tokenizer.decode(tokens[0].tolist())

        return output