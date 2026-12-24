"""Convert email text into word-sequence graphs.

Each token is a node. Consecutive tokens are joined in both directions. The
vocabulary is deliberately explicit so callers can fit it on training rows
only and map unseen test words to ``<UNK>``.
"""
from dataclasses import dataclass
import re
from typing import Iterable

import torch
from torch_geometric.data import Data


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
_TOKEN_RE = re.compile(r"\S+", flags=re.UNICODE)


@dataclass(frozen=True)
class GraphVocabulary:
    token_to_id: dict[str, int]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token_to_id)


def tokenize(text: str) -> list[str]:
    """Use whitespace-delimited words from the existing normalized text."""
    return _TOKEN_RE.findall(str(text))


def fit_vocabulary(training_texts: Iterable[str], min_freq: int = 1) -> GraphVocabulary:
    """Fit a deterministic vocabulary from training text only."""
    if min_freq < 1:
        raise ValueError("min_freq must be >= 1")
    counts: dict[str, int] = {}
    for text in training_texts:
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
    words = sorted(token for token, count in counts.items() if count >= min_freq
                   and token not in (PAD_TOKEN, UNK_TOKEN))
    token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    token_to_id.update({token: i + 2 for i, token in enumerate(words)})
    return GraphVocabulary(token_to_id)


def encode_email(text: str, vocabulary: GraphVocabulary, label: int | None = None) -> Data:
    """Build a PyG graph with one node per word and bidirectional sequence edges."""
    tokens = tokenize(text)
    if not tokens:
        # Keep empty emails representable as a single unknown node.
        tokens = [UNK_TOKEN]
    ids = [vocabulary.token_to_id.get(token, vocabulary.unk_id) for token in tokens]
    edge_pairs: list[tuple[int, int]] = []
    for left in range(len(ids) - 1):
        right = left + 1
        edge_pairs.extend(((left, right), (right, left)))
    edge_index = (torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
                  if edge_pairs else torch.empty((2, 0), dtype=torch.long))
    graph = Data(x=torch.tensor(ids, dtype=torch.long), edge_index=edge_index,
                 num_nodes=len(ids))
    if label is not None:
        graph.y = torch.tensor([int(label)], dtype=torch.float32)
    return graph
