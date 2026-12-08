import torch
from torch import nn

SEQ_LEN = 30
VOCAB_SIZE = 10_000


def causal_attention_mask(queries, keys, device):
    query = torch.arange(queries, device=device)[:, None]
    key = torch.arange(keys, device=device)[None, :]
    return query >= key


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        pos_embeddings = self.pos_emb(positions)
        token_embeddings = self.token_emb(x)
        return token_embeddings + pos_embeddings

class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        seq_len = x.size(1)

        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        attn_output, attn_weights = self.attn(
            x, x, x,
            attn_mask=~allowed,
            need_weights=True,
            average_attn_weights=True,
        )

        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights

class GPT(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        logits = self.lm_head(x)
        return logits, attn_weights

def make_model():
    # I use the embedding size, attention heads, and feed-forward width from the practical.
    return GPT(SEQ_LEN, VOCAB_SIZE, 256, 8, 512)
