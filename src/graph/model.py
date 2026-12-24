"""Graph Attention Network for email-level word-sequence classification."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class WordSequenceGAT(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 64,
                 hidden_dim: int = 64, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must include PAD and UNK")
        if heads < 1:
            raise ValueError("heads must be >= 1")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gat1 = GATConv(embedding_dim, hidden_dim, heads=heads,
                            concat=True, dropout=dropout, add_self_loops=True)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=1,
                            concat=False, dropout=dropout, add_self_loops=True)
        self.dropout = dropout
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, batch):
        x = self.embedding(batch.x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat1(x, batch.edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat2(x, batch.edge_index))
        pooled = global_mean_pool(x, batch.batch)
        return self.classifier(pooled).squeeze(-1)
