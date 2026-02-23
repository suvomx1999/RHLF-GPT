from typing import Dict, List, Tuple

import json
import os
import sys

import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from models.gpt import GPT, GPTConfig
from utils.dataset import InstructionDataset, SimpleTokenizer
from utils.generation import generate_response


def build_instruction_data_default() -> List[Dict[str, str]]:
    data: List[Dict[str, str]] = [
        {
            "prompt": "Translate to French: hello",
            "response": "bonjour",
        },
        {
            "prompt": "Translate to French: good morning",
            "response": "bonjour",
        },
        {
            "prompt": "Add numbers: 2 + 2",
            "response": "4",
        },
        {
            "prompt": "Add numbers: 3 + 5",
            "response": "8",
        },
        {
            "prompt": "Answer yes or no: is the sky blue",
            "response": "yes",
        },
        {
            "prompt": "Answer yes or no: is fire cold",
            "response": "no",
        },
    ]
    return data


def build_instruction_data() -> List[Dict[str, str]]:
    path = os.environ.get("SFT_DATA_PATH")
    if path is None:
        path = os.path.join(BASE_DIR, "data", "sft.jsonl")
    if os.path.exists(path):
        records: List[Dict[str, str]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "prompt" in obj and "response" in obj:
                    records.append({"prompt": obj["prompt"], "response": obj["response"]})
        if records:
            return records
    return build_instruction_data_default()


def build_tokenizer_and_dataset(
    block_size: int,
) -> Tuple[SimpleTokenizer, InstructionDataset]:
    data = build_instruction_data()
    texts: List[str] = []
    for item in data:
        texts.append(item["prompt"])
        texts.append(item["response"])
    tokenizer = SimpleTokenizer.from_texts(texts)
    dataset = InstructionDataset(data=data, tokenizer=tokenizer, block_size=block_size)
    return tokenizer, dataset


def train_sft() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_size = 64
    tokenizer, dataset = build_tokenizer_and_dataset(block_size=block_size)
    vocab_size = len(tokenizer.stoi)

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=2,
        n_head=4,
        n_embd=64,
        dropout=0.1,
    )
    model = GPT(config).to(device)

    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    losses: List[float] = []
    epochs = 5

    for epoch in range(epochs):
        for x, labels in loader:
            x = x.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, targets=labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        avg_loss = sum(losses) / len(losses)
        print("Epoch", epoch + 1, "average loss", avg_loss)

    if losses:
        print("Initial loss", losses[0])
        print("Final loss", losses[-1])

    metrics_path = os.path.join(BASE_DIR, "sft_metrics.pt")
    torch.save({"losses": losses}, metrics_path)

    model.eval()
    prompts = [
        "Translate to French: hello",
        "Add numbers: 2 + 2",
        "Answer yes or no: is the sky blue",
    ]
    for p in prompts:
        text = generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=p,
            max_new_tokens=8,
            device=device,
        )
        print("Prompt:", p)
        print("Response:", text)

    save_path = "policy_model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.__dict__,
            "stoi": tokenizer.stoi,
            "itos": tokenizer.itos,
        },
        save_path,
    )
    print("Saved policy model to", save_path)


if __name__ == "__main__":
    train_sft()
