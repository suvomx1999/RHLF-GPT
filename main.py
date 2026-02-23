import os
import sys
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from models.gpt import GPT, GPTConfig
from models.reward_model import RewardModel
from utils.dataset import InstructionDataset, SimpleTokenizer
from utils.generation import generate_response
from utils.kl_divergence import kl_divergence_with_logits


def build_instruction_data() -> List[Dict[str, str]]:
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


def load_sft_tokenizer_and_config() -> Tuple[SimpleTokenizer, GPTConfig]:
    ckpt_path = os.path.join(BASE_DIR, "policy_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    stoi = ckpt["stoi"]
    itos = ckpt["itos"]
    config_dict = ckpt["config"]
    tokenizer = SimpleTokenizer.from_state(stoi=stoi, itos=itos)
    config = GPTConfig(**config_dict)
    return tokenizer, config


def load_models_for_eval() -> Tuple[
    SimpleTokenizer, GPTConfig, GPT, GPT, GPT, RewardModel
]:
    tokenizer, config = load_sft_tokenizer_and_config()

    base_model = GPT(config)

    sft_ckpt_path = os.path.join(BASE_DIR, "policy_model.pt")
    sft_ckpt = torch.load(sft_ckpt_path, map_location="cpu")
    sft_model = GPT(config)
    sft_model.load_state_dict(sft_ckpt["model_state"])

    ppo_ckpt_path = os.path.join(BASE_DIR, "ppo_policy_model.pt")
    ppo_ckpt = torch.load(ppo_ckpt_path, map_location="cpu")
    ppo_model = GPT(config)
    ppo_model.load_state_dict(ppo_ckpt["model_state"])

    reward_ckpt_path = os.path.join(BASE_DIR, "reward_model.pt")
    reward_ckpt = torch.load(reward_ckpt_path, map_location="cpu")
    reward_config = GPTConfig(**reward_ckpt["config"])
    reward_model = RewardModel(
        config=reward_config, pad_token_id=reward_ckpt["pad_token_id"]
    )
    reward_model.load_state_dict(reward_ckpt["model_state"])

    return tokenizer, config, base_model, sft_model, ppo_model, reward_model


def compute_average_reward(
    model: GPT,
    tokenizer: SimpleTokenizer,
    reward_model: RewardModel,
    prompts: List[str],
    device: torch.device,
) -> float:
    model.to(device)
    reward_model.to(device)
    model.eval()
    reward_model.eval()

    rewards: List[float] = []
    special = tokenizer.special_tokens
    block_size = model.config.block_size

    with torch.no_grad():
        for p in prompts:
            response = generate_response(
                model=model,
                tokenizer=tokenizer,
                prompt=p,
                max_new_tokens=16,
                device=device,
            )
            prompt_ids = tokenizer.encode(p)
            response_ids = tokenizer.encode(response)
            seq: List[int] = (
                [special.bos]
                + prompt_ids
                + [special.sep]
                + response_ids
                + [special.eos]
            )
            if len(seq) > block_size:
                seq = seq[:block_size]
            if len(seq) < block_size:
                seq = seq + [special.pad] * (block_size - len(seq))
            seq_t = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
            r = reward_model(seq_t)
            rewards.append(float(r.item()))

    if not rewards:
        return 0.0
    return sum(rewards) / len(rewards)


def compute_kl_between_models(
    model_p: GPT,
    model_q: GPT,
    tokenizer: SimpleTokenizer,
    prompts: List[str],
    device: torch.device,
) -> float:
    model_p.to(device)
    model_q.to(device)
    model_p.eval()
    model_q.eval()

    special = tokenizer.special_tokens
    block_size = model_p.config.block_size

    kls: List[float] = []
    with torch.no_grad():
        for p in prompts:
            prompt_ids = tokenizer.encode(p)
            seq: List[int] = [special.bos] + prompt_ids + [special.sep]
            if len(seq) > block_size:
                seq = seq[-block_size:]
            x = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
            logits_p, _ = model_p(x)
            logits_q, _ = model_q(x)
            kl = kl_divergence_with_logits(logits_p, logits_q)
            kls.append(float(kl.item()))
    if not kls:
        return 0.0
    return sum(kls) / len(kls)


class PerplexityDataset(Dataset):
    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: SimpleTokenizer,
        block_size: int,
    ) -> None:
        self.inner = InstructionDataset(
            data=data,
            tokenizer=tokenizer,
            block_size=block_size,
        )

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int):
        return self.inner[idx]


def compute_perplexity(
    model: GPT,
    tokenizer: SimpleTokenizer,
    device: torch.device,
) -> float:
    model.to(device)
    model.eval()

    data = build_instruction_data()
    block_size = model.config.block_size
    dataset = PerplexityDataset(data=data, tokenizer=tokenizer, block_size=block_size)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    nll_sum = 0.0
    n_tokens = 0

    with torch.no_grad():
        for x, labels in loader:
            x = x.to(device)
            labels = labels.to(device)
            logits, _ = model(x)
            vocab_size = logits.size(-1)
            log_probs = torch.log_softmax(logits, dim=-1)
            labels_flat = labels.view(-1)
            mask = labels_flat != -100
            log_probs_flat = log_probs.view(-1, vocab_size)
            log_probs_selected = log_probs_flat[torch.arange(log_probs_flat.size(0)), labels_flat.clamp(min=0)]
            log_probs_selected = log_probs_selected[mask]
            nll_sum += float(-log_probs_selected.sum().item())
            n_tokens += int(mask.sum().item())

    if n_tokens == 0:
        return float("inf")
    nll = nll_sum / n_tokens
    return float(torch.exp(torch.tensor(nll)).item())


def evaluate_models() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompts = [
        "Translate to French: hello",
        "Translate to French: good morning",
        "Add numbers: 2 + 2",
        "Add numbers: 3 + 5",
        "Answer yes or no: is the sky blue",
        "Answer yes or no: is fire cold",
    ]

    (
        tokenizer,
        config,
        base_model,
        sft_model,
        ppo_model,
        reward_model,
    ) = load_models_for_eval()

    print("=== Sample generations ===")
    for name, model in [
        ("Base GPT", base_model),
        ("SFT", sft_model),
        ("PPO", ppo_model),
    ]:
        model.to(device)
        model.eval()
        print("---", name, "---")
        with torch.no_grad():
            for p in prompts:
                resp = generate_response(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=p,
                    max_new_tokens=16,
                    device=device,
                )
                print("Prompt:", p)
                print("Response:", resp)
        print()

    print("=== Average reward (reward model) ===")
    base_reward = compute_average_reward(
        base_model, tokenizer, reward_model, prompts, device
    )
    sft_reward = compute_average_reward(
        sft_model, tokenizer, reward_model, prompts, device
    )
    ppo_reward = compute_average_reward(
        ppo_model, tokenizer, reward_model, prompts, device
    )
    print("Base GPT average reward:", base_reward)
    print("SFT average reward:", sft_reward)
    print("PPO average reward:", ppo_reward)

    print("=== KL divergence between policies ===")
    kl_sft_ppo = compute_kl_between_models(
        ppo_model, sft_model, tokenizer, prompts, device
    )
    print("KL(PPO || SFT):", kl_sft_ppo)

    print("=== Perplexity on instruction data (response tokens) ===")
    base_ppl = compute_perplexity(base_model, tokenizer, device)
    sft_ppl = compute_perplexity(sft_model, tokenizer, device)
    ppo_ppl = compute_perplexity(ppo_model, tokenizer, device)
    print("Base GPT perplexity:", base_ppl)
    print("SFT perplexity:", sft_ppl)
    print("PPO perplexity:", ppo_ppl)

    print("=== Preference according to reward model (PPO vs SFT) ===")
    sft_better = 0
    ppo_better = 0
    ties = 0
    with torch.no_grad():
        for p in prompts:
            sft_resp = generate_response(
                model=sft_model,
                tokenizer=tokenizer,
                prompt=p,
                max_new_tokens=16,
                device=device,
            )
            ppo_resp = generate_response(
                model=ppo_model,
                tokenizer=tokenizer,
                prompt=p,
                max_new_tokens=16,
                device=device,
            )
            prompt_ids = tokenizer.encode(p)
            sft_ids = tokenizer.encode(sft_resp)
            ppo_ids = tokenizer.encode(ppo_resp)
            special = tokenizer.special_tokens
            block_size = config.block_size

            sft_seq: List[int] = (
                [special.bos]
                + prompt_ids
                + [special.sep]
                + sft_ids
                + [special.eos]
            )
            ppo_seq: List[int] = (
                [special.bos]
                + prompt_ids
                + [special.sep]
                + ppo_ids
                + [special.eos]
            )
            if len(sft_seq) > block_size:
                sft_seq = sft_seq[:block_size]
            if len(ppo_seq) > block_size:
                ppo_seq = ppo_seq[:block_size]
            if len(sft_seq) < block_size:
                sft_seq = sft_seq + [special.pad] * (block_size - len(sft_seq))
            if len(ppo_seq) < block_size:
                ppo_seq = ppo_seq + [special.pad] * (block_size - len(ppo_seq))

            sft_t = torch.tensor(
                sft_seq, dtype=torch.long, device=device
            ).unsqueeze(0)
            ppo_t = torch.tensor(
                ppo_seq, dtype=torch.long, device=device
            ).unsqueeze(0)
            r_sft = float(reward_model(sft_t).item())
            r_ppo = float(reward_model(ppo_t).item())
            if r_ppo > r_sft:
                ppo_better += 1
            elif r_sft > r_ppo:
                sft_better += 1
            else:
                ties += 1

    total = sft_better + ppo_better + ties
    if total > 0:
        print("PPO preferred (reward model) on", ppo_better, "of", total, "prompts")
        print("SFT preferred on", sft_better, "prompts")
        print("Ties on", ties, "prompts")
        print(
            "PPO preference percentage:",
            100.0 * ppo_better / total,
        )


if __name__ == "__main__":
    evaluate_models()
