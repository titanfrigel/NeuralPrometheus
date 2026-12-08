from torch import nn, Tensor
from prometheus.config import ModelConfig, load_config
from prometheus.model import Model

class MyLLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.model = Model(config)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


def generate(config_path: str, prompt: str) -> None:
    config = load_config(config_path)

    llm = MyLLM(config)

    #Tokenizer

    logits = llm((1, 2, 3))

    #Logits -> Words

    print("Bla Bla")