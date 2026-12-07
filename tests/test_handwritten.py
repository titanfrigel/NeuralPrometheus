"""Enforce the hand-written rule on src/prometheus (see AGENTS.md).

From torch.nn only the containers Module, Parameter and ModuleList are allowed; library layers
(torch.nn.functional, nn.Linear, torch.rms_norm, ...) and the reference libraries are not.
"""

import ast
from pathlib import Path

import pytest

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src" / "prometheus"

ALLOWED_NN = {"Module", "Parameter", "ModuleList"}

# torch.<name> functions that implement a whole layer, plus back doors to the compiled operators.
BANNED_TORCH = {
    "rms_norm", "layer_norm", "group_norm", "batch_norm", "instance_norm",
    "embedding", "embedding_bag", "bilinear", "conv1d", "conv2d", "conv3d",
    "dropout", "alpha_dropout", "feature_dropout",
    "prelu", "selu", "celu", "rrelu", "threshold", "pixel_shuffle",
    "ops", "_C",
}

BANNED_PACKAGES = {"transformers", "tokenizers"}


def check_name(qualified: str) -> str | None:
    """Return why a fully qualified name breaks the rule, or None if it is allowed."""
    parts = qualified.split(".")
    if parts[0] in BANNED_PACKAGES:
        return f"{parts[0]} is the reference implementation, for tests only"
    if parts[0] != "torch" or len(parts) < 2:
        return None
    if parts[1] == "nn":
        if len(parts) >= 3 and parts[2] not in ALLOWED_NN:
            return f"torch.nn.{parts[2]} is not allowed; use only {sorted(ALLOWED_NN)}"
        return None
    if parts[1] in BANNED_TORCH:
        return f"torch.{parts[1]} is a library layer; build it from tensor operations"
    return None


def violations(source: str, filename: str = "<source>") -> list[str]:
    """List every place in a module's source that breaks the rule, as 'file:line: reason'."""
    tree = ast.parse(source, filename=filename)
    aliases: dict[str, str] = {}  # local name -> the qualified name it refers to
    found: list[str] = []

    def report(node: ast.AST, qualified: str) -> None:
        reason = check_name(qualified)
        if reason is not None:
            found.append(f"{filename}:{node.lineno}: {qualified}: {reason}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                report(node, alias.name)
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            report(node, node.module)
            for alias in node.names:
                qualified = f"{node.module}.{alias.name}"
                report(node, qualified)
                aliases[alias.asname or alias.name] = qualified

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            qualified = _resolve(node, aliases)
            if qualified is not None:
                report(node, qualified)

    return sorted(set(found))


def _resolve(node: ast.Attribute, aliases: dict[str, str]) -> str | None:
    """Turn an attribute chain such as nn.functional.silu into torch.nn.functional.silu."""
    names: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        names.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name) or current.id not in aliases:
        return None
    return ".".join([aliases[current.id], *reversed(names)])


def _source_files() -> list[Path]:
    return sorted(SOURCE_DIR.rglob("*.py"))


@pytest.mark.parametrize("path", _source_files(), ids=lambda p: p.name)
def test_source_follows_the_handwritten_rule(path: Path) -> None:
    found = violations(path.read_text(encoding="utf-8"), filename=path.name)
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    "source",
    [
        "import torch\nx = torch.nn.functional.silu(y)",
        "import torch.nn.functional as F",
        "from torch.nn import functional as F",
        "from torch.nn.functional import scaled_dot_product_attention",
        "from torch import nn\nlayer = nn.Linear(4, 4)",
        "import torch.nn as nn\nnorm = nn.RMSNorm(4)",
        "from torch.nn import Embedding",
        "from torch.nn import init",
        "import torch\ny = torch.rms_norm(x, (4,))",
        "import torch\ny = torch.embedding(w, ids)",
        "import torch as t\ny = t.layer_norm(x, (4,))",
        "import torch\ny = torch.ops.aten.linear(x, w)",
        "import transformers",
        "from tokenizers import Tokenizer",
    ],
)
def test_checker_catches_library_layers(source: str) -> None:
    assert violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "import torch\nfrom torch import nn\nclass M(nn.Module):\n    pass",
        "from torch.nn import Module, Parameter, ModuleList",
        "import torch\np = torch.nn.Parameter(torch.ones(4))",
        "import torch\ny = torch.softmax(x, dim=-1) @ v",
        "import torch\ny = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)",
        "import torch\ny = torch.multinomial(torch.topk(p, 5).values, 1)",
        "from prometheus.config import load_config",
    ],
)
def test_checker_allows_tensor_primitives(source: str) -> None:
    assert violations(source) == []
