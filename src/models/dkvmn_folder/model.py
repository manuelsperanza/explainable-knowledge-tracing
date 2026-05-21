import torch
import torch.nn as nn
from .memory import DKVMN   # unchanged


class DKVMNModel(nn.Module):
    """
    DKVMN enriched with topic_id and difficulty features.

    Key stream  (attention / addressing):
        q_embed  (q_embed_dim)
      + topic_embed (topic_embed_dim)
      + difficulty_embed (diff_embed_dim)
      → projected to key_dim via a linear layer

    Value stream (write):
        qa_embed (qa_embed_dim)
      + topic_embed
      + difficulty_embed
      → projected to value_dim via a linear layer

    Everything else (DKVMN memory, read MLP, final FC) is identical to v1.
    """
    def __init__(self,
                 n_question,   seqlen,
                 q_embed_dim,  qa_embed_dim,
                 memory_size,
                 n_topic,      n_difficulty,
                 topic_embed_dim=10, diff_embed_dim=5,
                 final_fc_dim=50):
        super().__init__()
        self.n_question = n_question
        self.seqlen     = seqlen

        # ── Embeddings ────────────────────────────────────────────────────
        self.q_embed     = nn.Embedding(n_question + 1,     q_embed_dim,     padding_idx=0)
        self.qa_embed    = nn.Embedding(n_question * 2 + 1, qa_embed_dim,    padding_idx=0)
        self.topic_embed = nn.Embedding(n_topic + 1,        topic_embed_dim, padding_idx=0)
        self.diff_embed  = nn.Embedding(n_difficulty + 1,   diff_embed_dim,  padding_idx=0)

        # ── Projection layers ─────────────────────────────────────────────
        # Key stream: richer input → key_dim (= q_embed_dim for DKVMN key)
        key_in_dim   = q_embed_dim + topic_embed_dim + diff_embed_dim
        self.key_proj = nn.Linear(key_in_dim, q_embed_dim)

        # Value stream: richer input → value_dim (= qa_embed_dim)
        val_in_dim    = qa_embed_dim + topic_embed_dim + diff_embed_dim
        self.val_proj = nn.Linear(val_in_dim, qa_embed_dim)

        # ── DKVMN ─────────────────────────────────────────────────────────
        self.dkvmn = DKVMN(memory_size=memory_size,
                           key_dim=q_embed_dim,
                           value_dim=qa_embed_dim)

        # ── Prediction MLP ────────────────────────────────────────────────
        self.input_fc = nn.Linear(q_embed_dim, 50)
        self.read_fc  = nn.Linear(qa_embed_dim + 50, final_fc_dim)
        self.final_fc = nn.Linear(final_fc_dim, 1)

    def forward(self, q_data, qa_data, topic_data, diff_data):
        """
        All inputs : (batch_size, seqlen)  int tensors
        Returns    : (batch_size, seqlen)  float predictions in (0,1)
        """
        batch_size, seqlen = q_data.shape

        q_emb    = self.q_embed(q_data)       # (B, T, q_dim)
        qa_emb   = self.qa_embed(qa_data)     # (B, T, qa_dim)
        top_emb  = self.topic_embed(topic_data)   # (B, T, top_dim)
        dif_emb  = self.diff_embed(diff_data)     # (B, T, dif_dim)

        # Projected key / value inputs
        key_in = torch.cat([q_emb,  top_emb, dif_emb], dim=-1)  # (B,T, key_in_dim)
        val_in = torch.cat([qa_emb, top_emb, dif_emb], dim=-1)  # (B,T, val_in_dim)
        key_in = torch.tanh(self.key_proj(key_in))   # (B, T, q_embed_dim)
        val_in = torch.tanh(self.val_proj(val_in))   # (B, T, qa_embed_dim)

        memory_value = self.dkvmn.init_value_memory(batch_size)

        pred_list = []
        for t in range(seqlen):
            k = key_in[:, t, :]   # (B, q_embed_dim)
            v = val_in[:, t, :]   # (B, qa_embed_dim)

            w = self.dkvmn.attention(k)           # (B, M)
            r = self.dkvmn.read(memory_value, w)  # (B, V)
            memory_value = self.dkvmn.write(memory_value, w, v)

            inp  = torch.tanh(self.input_fc(k))        # (B, 50)
            fc   = torch.tanh(self.read_fc(torch.cat([r, inp], dim=1)))
            logit = self.final_fc(fc).squeeze(1)        # (B,)
            pred_list.append(torch.sigmoid(logit))

        return torch.stack(pred_list, dim=1)   # (B, T)