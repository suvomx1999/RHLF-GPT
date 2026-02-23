from typing import Optional

import os
import sys

import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from models.gpt import GPT
from utils.dataset import SimpleTokenizer


def generate_response(
    model: GPT,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int = 32,
    device: Optional[torch.device] = None,
) -> str:
    if device is None:
        device = next(model.parameters()).device

    special = tokenizer.special_tokens
    model.eval()

    with torch.no_grad():
        prompt_ids = tokenizer.encode(prompt)
        seq = [special.bos] + prompt_ids + [special.sep]
        if len(seq) > model.config.block_size:
            seq = seq[-model.config.block_size :]

        input_ids = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)

        for _ in range(max_new_tokens):
            logits, _ = model(input_ids)
            next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits, dim=-1)
            next_token_id = torch.argmax(probs, dim=-1)
            next_id = int(next_token_id.item())

            if next_id == special.eos:
                break

            if input_ids.size(1) >= model.config.block_size:
                break

            next_token_tensor = next_token_id.unsqueeze(0)
            input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

        generated_ids = input_ids[0].tolist()
        if special.sep in generated_ids:
            sep_index = generated_ids.index(special.sep)
            response_ids = generated_ids[sep_index + 1 :]
        else:
            response_ids = []

        text = tokenizer.decode(response_ids, skip_special=True)
        return text
