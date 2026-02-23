import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gpt import GPTConfig, Block


class RewardModel(nn.Module):
    def __init__(self, config: GPTConfig, pad_token_id: int) -> None:
        super().__init__()
        self.config = config
        self.pad_token_id = pad_token_id

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.value_head = nn.Linear(config.n_embd, 1)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.size()
        if t > self.config.block_size:
            raise ValueError("Sequence length exceeds block size")

        device = input_ids.device
        pos = torch.arange(0, t, device=device, dtype=torch.long).unsqueeze(0)

        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        mask = (input_ids != self.pad_token_id).long()
        lengths = mask.sum(dim=1)
        lengths = torch.clamp(lengths, min=1)
        last_indices = lengths - 1
        last_indices = last_indices.view(b, 1, 1).expand(-1, 1, x.size(-2))
        x_last = x.gather(dim=1, index=last_indices).squeeze(1)

        rewards = self.value_head(x_last).squeeze(-1)
        return rewards
