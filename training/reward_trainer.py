from typing import Dict, List, Tuple

import json
import os
import sys

import torch
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from models.gpt import GPTConfig
from models.reward_model import RewardModel
from utils.dataset import SimpleTokenizer


class PreferenceDataset(Dataset):
    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: SimpleTokenizer,
        block_size: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.special = tokenizer.special_tokens
        self.examples: List[Tuple[List[int], List[int]]] = []

        for item in data:
            prompt = item["prompt"]
            chosen = item["chosen"]
            rejected = item["rejected"]

            chosen_ids = self._encode_pair(prompt, chosen)
            rejected_ids = self._encode_pair(prompt, rejected)
            self.examples.append((chosen_ids, rejected_ids))

    def _encode_pair(self, prompt: str, response: str) -> List[int]:
        prompt_ids = self.tokenizer.encode(prompt)
        response_ids = self.tokenizer.encode(response)
        seq: List[int] = (
            [self.special.bos]
            + prompt_ids
            + [self.special.sep]
            + response_ids
            + [self.special.eos]
        )
        if len(seq) > self.block_size:
            seq = seq[: self.block_size]
        if len(seq) < self.block_size:
            pad_len = self.block_size - len(seq)
            seq = seq + [self.special.pad] * pad_len
        return seq

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        chosen, rejected = self.examples[idx]
        chosen_t = torch.tensor(chosen, dtype=torch.long)
        rejected_t = torch.tensor(rejected, dtype=torch.long)
        return chosen_t, rejected_t


def build_preference_data_default() -> List[Dict[str, str]]:
    data: List[Dict[str, str]] = [
        {
            "prompt": "Translate to French: hello",
            "chosen": "bonjour",
            "rejected": "hello",
        },
        {
            "prompt": "Translate to French: good morning",
            "chosen": "bonjour",
            "rejected": "good morning",
        },
        {
            "prompt": "Add numbers: 2 + 2",
            "chosen": "4",
            "rejected": "5",
        },
        {
            "prompt": "Add numbers: 3 + 5",
            "chosen": "8",
            "rejected": "5",
        },
        {
            "prompt": "Answer yes or no: is the sky blue",
            "chosen": "yes",
            "rejected": "no",
        },
        {
            "prompt": "Answer yes or no: is fire cold",
            "chosen": "no",
            "rejected": "yes",
        },
    ]
    return data


def build_preference_data() -> List[Dict[str, str]]:
    path = os.environ.get("PREF_DATA_PATH")
    if path is None:
        path = os.path.join(BASE_DIR, "data", "preferences.jsonl")
    if os.path.exists(path):
        records: List[Dict[str, str]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if (
                    "prompt" in obj
                    and "chosen" in obj
                    and "rejected" in obj
                ):
                    records.append(
                        {
                            "prompt": obj["prompt"],
                            "chosen": obj["chosen"],
                            "rejected": obj["rejected"],
                        }
                    )
        if records:
            return records
    return build_preference_data_default()


def load_sft_tokenizer_and_config() -> Tuple[SimpleTokenizer, GPTConfig]:
    ckpt_path = os.path.join(BASE_DIR, "policy_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    stoi = ckpt["stoi"]
    itos = ckpt["itos"]
    config_dict = ckpt["config"]
    tokenizer = SimpleTokenizer.from_state(stoi=stoi, itos=itos)
    config = GPTConfig(**config_dict)
    return tokenizer, config


def train_reward_model() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer, gpt_config = load_sft_tokenizer_and_config()
    block_size = gpt_config.block_size
    pad_id = tokenizer.special_tokens.pad

    data = build_preference_data()
    dataset = PreferenceDataset(data=data, tokenizer=tokenizer, block_size=block_size)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    reward_model = RewardModel(config=gpt_config, pad_token_id=pad_id).to(device)
    optimizer = torch.optim.AdamW(reward_model.parameters(), lr=1e-4)

    epochs = 5
    all_losses: List[float] = []

    for epoch in range(epochs):
        epoch_losses: List[float] = []
        for chosen, rejected in loader:
            chosen = chosen.to(device)
            rejected = rejected.to(device)

            r_chosen = reward_model(chosen)
            r_rejected = reward_model(rejected)

            diff = r_chosen - r_rejected
            loss = -torch.log(torch.sigmoid(diff)).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            value = float(loss.item())
            epoch_losses.append(value)
            all_losses.append(value)

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        print("Epoch", epoch + 1, "average loss", avg_loss)

    if all_losses:
        print("Initial loss", all_losses[0])
        print("Final loss", all_losses[-1])

    metrics_path = os.path.join(BASE_DIR, "reward_metrics.pt")
    torch.save({"losses": all_losses}, metrics_path)

    reward_model.eval()
    with torch.no_grad():
        total = 0
        correct = 0
        rewards_chosen: List[float] = []
        rewards_rejected: List[float] = []
        for chosen, rejected in loader:
            chosen = chosen.to(device)
            rejected = rejected.to(device)
            r_chosen = reward_model(chosen)
            r_rejected = reward_model(rejected)
            rewards_chosen.extend(r_chosen.cpu().tolist())
            rewards_rejected.extend(r_rejected.cpu().tolist())
            total += chosen.size(0)
            correct += int((r_chosen > r_rejected).sum().item())

        if total > 0:
            accuracy = correct / total
            print("Validation fraction r_chosen > r_rejected:", accuracy)

        if rewards_chosen and rewards_rejected:
            all_rewards = torch.tensor(
                rewards_chosen + rewards_rejected, dtype=torch.float32
            )
            print("Reward mean", float(all_rewards.mean().item()))
            print("Reward std", float(all_rewards.std(unbiased=False).item()))
            print("Reward min", float(all_rewards.min().item()))
            print("Reward max", float(all_rewards.max().item()))

    save_path = os.path.join(BASE_DIR, "reward_model.pt")
    torch.save(
        {
            "model_state": reward_model.state_dict(),
            "config": gpt_config.__dict__,
            "pad_token_id": pad_id,
            "stoi": tokenizer.stoi,
            "itos": tokenizer.itos,
        },
        save_path,
    )
    print("Saved reward model to", save_path)


if __name__ == "__main__":
    train_reward_model()
