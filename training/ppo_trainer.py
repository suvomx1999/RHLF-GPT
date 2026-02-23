from typing import Dict, List, Tuple

import os
import sys

import torch
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from models.gpt import GPT, GPTConfig
from models.reward_model import RewardModel
from utils.dataset import SimpleTokenizer
from utils.kl_divergence import kl_divergence_with_logits


class PromptDataset(Dataset):
    def __init__(self, prompts: List[str]) -> None:
        self.prompts = prompts

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> str:
        return self.prompts[idx]


def load_tokenizer_config_and_models() -> Tuple[
    SimpleTokenizer, GPTConfig, GPT, GPT, RewardModel
]:
    sft_ckpt_path = os.path.join(BASE_DIR, "policy_model.pt")
    reward_ckpt_path = os.path.join(BASE_DIR, "reward_model.pt")

    sft_ckpt = torch.load(sft_ckpt_path, map_location="cpu")
    stoi = sft_ckpt["stoi"]
    itos = sft_ckpt["itos"]
    config_dict = sft_ckpt["config"]
    tokenizer = SimpleTokenizer.from_state(stoi=stoi, itos=itos)
    gpt_config = GPTConfig(**config_dict)

    policy = GPT(gpt_config)
    policy.load_state_dict(sft_ckpt["model_state"])

    ref_policy = GPT(gpt_config)
    ref_policy.load_state_dict(sft_ckpt["model_state"])
    for p in ref_policy.parameters():
        p.requires_grad = False

    reward_ckpt = torch.load(reward_ckpt_path, map_location="cpu")
    pad_token_id = reward_ckpt["pad_token_id"]
    reward_config = GPTConfig(**reward_ckpt["config"])
    reward_model = RewardModel(config=reward_config, pad_token_id=pad_token_id)
    reward_model.load_state_dict(reward_ckpt["model_state"])
    for p in reward_model.parameters():
        p.requires_grad = False

    return tokenizer, gpt_config, policy, ref_policy, reward_model


def encode_prompt(tokenizer: SimpleTokenizer, prompt: str, block_size: int) -> List[int]:
    special = tokenizer.special_tokens
    prompt_ids = tokenizer.encode(prompt)
    seq: List[int] = [special.bos] + prompt_ids + [special.sep]
    if len(seq) > block_size:
        seq = seq[-block_size:]
    return seq


def pad_to_block(seq: List[int], pad_id: int, block_size: int) -> List[int]:
    if len(seq) > block_size:
        return seq[:block_size]
    if len(seq) < block_size:
        seq = seq + [pad_id] * (block_size - len(seq))
    return seq


def generate_episode(
    policy: GPT,
    ref_policy: GPT,
    reward_model: RewardModel,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int,
    beta: float,
    gamma: float,
    device: torch.device,
) -> Dict:
    block_size = policy.config.block_size
    special = tokenizer.special_tokens

    policy.eval()
    ref_policy.eval()
    reward_model.eval()

    with torch.no_grad():
        prefix_ids = encode_prompt(tokenizer, prompt, block_size)
        input_ids = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(
            0
        )

        generated_ids: List[int] = []
        logprobs_old: List[float] = []
        kls: List[float] = []

        for _ in range(max_new_tokens):
            logits_policy, _ = policy(input_ids)
            logits_ref, _ = ref_policy(input_ids)

            next_logits_policy = logits_policy[:, -1, :]
            next_logits_ref = logits_ref[:, -1, :]

            logprobs_policy = torch.log_softmax(next_logits_policy, dim=-1)
            logprobs_ref = torch.log_softmax(next_logits_ref, dim=-1)

            probs = logprobs_policy.exp()
            next_token = torch.multinomial(probs, num_samples=1)
            next_id = int(next_token.item())

            logprob_policy = logprobs_policy[0, next_id]
            logprob_ref = logprobs_ref[0, next_id]

            logprobs_old.append(float(logprob_policy.item()))

            kl_token = (probs * (logprobs_policy - logprobs_ref)).sum(dim=-1)
            kls.append(float(kl_token.item()))

            generated_ids.append(next_id)

            if next_id == special.eos:
                input_ids = torch.cat([input_ids, next_token], dim=1)
                break

            if input_ids.size(1) >= block_size:
                break

            input_ids = torch.cat([input_ids, next_token], dim=1)

        full_ids = input_ids[0].tolist()
        padded_ids = pad_to_block(
            full_ids + [special.eos], pad_id=special.pad, block_size=block_size
        )
        reward_input = torch.tensor(
            padded_ids, dtype=torch.long, device=device
        ).unsqueeze(0)
        rewards = reward_model(reward_input)

        base_reward = float(rewards.item())
        if kls:
            kl_mean = sum(kls) / len(kls)
        else:
            kl_mean = 0.0

        def compute_repetition_penalty(ids: List[int]) -> float:
            if not ids:
                return 0.0
            max_run = 1
            current_run = 1
            for i in range(1, len(ids)):
                if ids[i] == ids[i - 1]:
                    current_run += 1
                    if current_run > max_run:
                        max_run = current_run
                else:
                    current_run = 1
            if max_run <= 3:
                return 0.0
            return float(max_run - 3)

        repetition_penalty = compute_repetition_penalty(response_ids)
        total_reward = base_reward - beta * kl_mean - gamma * repetition_penalty

        if special.sep in full_ids:
            sep_index = full_ids.index(special.sep)
            response_ids = full_ids[sep_index + 1 :]
        else:
            response_ids = []

        response_text = tokenizer.decode(response_ids, skip_special=True)

    return {
        "prompt": prompt,
        "full_ids": full_ids,
        "response_ids": response_ids,
        "response_text": response_text,
        "logprobs_old": torch.tensor(logprobs_old, dtype=torch.float32, device=device),
        "reward": total_reward,
        "kl_mean": kl_mean,
    }


def ppo_update(
    policy: GPT,
    ref_policy: GPT,
    episodes: List[Dict],
    tokenizer: SimpleTokenizer,
    optimizer: torch.optim.Optimizer,
    epsilon_clip: float,
    entropy_coef: float,
    device: torch.device,
) -> Tuple[float, float]:
    policy.train()
    ref_policy.eval()

    special = tokenizer.special_tokens
    all_losses: List[float] = []
    all_entropies: List[float] = []

    rewards = torch.tensor([e["reward"] for e in episodes], dtype=torch.float32)
    advantages = rewards - rewards.mean()
    if advantages.std(unbiased=False) > 0:
        advantages = advantages / advantages.std(unbiased=False)

    for idx, episode in enumerate(episodes):
        full_ids = episode["full_ids"]
        if special.sep in full_ids:
            sep_index = full_ids.index(special.sep)
            response_start = sep_index + 1
        else:
            response_start = len(full_ids)
        logprobs_old = episode["logprobs_old"]
        if logprobs_old.numel() == 0:
            continue

        input_ids = torch.tensor(
            full_ids, dtype=torch.long, device=device
        ).unsqueeze(0)

        logits_policy, _ = policy(input_ids)

        logits_response = logits_policy[:, response_start - 1 : response_start - 1 + len(logprobs_old), :]
        logprobs = torch.log_softmax(logits_response, dim=-1)

        response_ids = full_ids[response_start : response_start + len(logprobs_old)]
        token_ids = torch.tensor(response_ids, dtype=torch.long, device=device).unsqueeze(
            0
        )

        logprobs_taken = logprobs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(
            -1
        )[0]

        ratios = torch.exp(logprobs_taken - logprobs_old)
        adv = advantages[idx]
        surr1 = ratios * adv
        surr2 = torch.clamp(ratios, 1.0 - epsilon_clip, 1.0 + epsilon_clip) * adv
        policy_loss = -torch.min(surr1, surr2).mean()

        probs = logprobs.exp()
        entropy = -(probs * logprobs).sum(dim=-1).mean()

        loss = policy_loss - entropy_coef * entropy

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        all_losses.append(float(loss.item()))
        all_entropies.append(float(entropy.item()))

    mean_loss = sum(all_losses) / len(all_losses) if all_losses else 0.0
    mean_entropy = sum(all_entropies) / len(all_entropies) if all_entropies else 0.0
    return mean_loss, mean_entropy


def train_ppo() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer, gpt_config, policy, ref_policy, reward_model = (
        load_tokenizer_config_and_models()
    )
    policy.to(device)
    ref_policy.to(device)
    reward_model.to(device)

    prompts = [
        "Translate to French: hello",
        "Translate to French: good morning",
        "Add numbers: 2 + 2",
        "Add numbers: 3 + 5",
        "Answer yes or no: is the sky blue",
        "Answer yes or no: is fire cold",
    ]
    dataset = PromptDataset(prompts)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=5e-5)
    beta = 0.1
    gamma = 0.01
    epsilon_clip = 0.2
    entropy_coef = 0.001
    max_new_tokens = 8
    ppo_epochs = 4
    outer_iters = 5

    reward_history: List[float] = []
    kl_history: List[float] = []

    for outer in range(outer_iters):
        episodes: List[Dict] = []
        rewards: List[float] = []
        kls: List[float] = []

        for batch_prompts in loader:
            for p in batch_prompts:
                episode = generate_episode(
                    policy=policy,
                    ref_policy=ref_policy,
                    reward_model=reward_model,
                    tokenizer=tokenizer,
                    prompt=p,
                    max_new_tokens=max_new_tokens,
                    beta=beta,
                    gamma=gamma,
                    device=device,
                )
                episodes.append(episode)
                rewards.append(episode["reward"])
                kls.append(episode["kl_mean"])

        mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
        mean_kl = sum(kls) / len(kls) if kls else 0.0
        reward_history.append(mean_reward)
        kl_history.append(mean_kl)

        print("Iteration", outer + 1, "mean reward", mean_reward, "mean KL", mean_kl)

        for _ in range(ppo_epochs):
            loss, entropy = ppo_update(
                policy=policy,
                ref_policy=ref_policy,
                episodes=episodes,
                tokenizer=tokenizer,
                optimizer=optimizer,
                epsilon_clip=epsilon_clip,
                entropy_coef=entropy_coef,
                device=device,
            )
            print("PPO epoch loss", loss, "entropy", entropy)

    if reward_history:
        print("Initial mean reward", reward_history[0])
        print("Final mean reward", reward_history[-1])
    if kl_history:
        print("KL history", kl_history)

    metrics_path = os.path.join(BASE_DIR, "ppo_metrics.pt")
    torch.save(
        {
            "mean_rewards": reward_history,
            "mean_kls": kl_history,
        },
        metrics_path,
    )

    policy.eval()
    with torch.no_grad():
        for p in prompts:
            prefix_ids = encode_prompt(tokenizer, p, policy.config.block_size)
            input_ids = torch.tensor(
                prefix_ids, dtype=torch.long, device=device
            ).unsqueeze(0)
            for _ in range(max_new_tokens):
                logits, _ = policy(input_ids)
                next_logits = logits[:, -1, :]
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
                next_id = int(next_token.item())
                if input_ids.size(1) >= policy.config.block_size:
                    break
                input_ids = torch.cat([input_ids, next_token], dim=1)
                if next_id == tokenizer.special_tokens.eos:
                    break
            full_ids = input_ids[0].tolist()
            if tokenizer.special_tokens.sep in full_ids:
                sep_index = full_ids.index(tokenizer.special_tokens.sep)
                response_ids = full_ids[sep_index + 1 :]
            else:
                response_ids = []
            response_text = tokenizer.decode(response_ids, skip_special=True)
            print("Prompt:", p)
            print("PPO response:", response_text)

    save_path = os.path.join(BASE_DIR, "ppo_policy_model.pt")
    torch.save(
        {
            "model_state": policy.state_dict(),
            "config": gpt_config.__dict__,
            "stoi": tokenizer.stoi,
            "itos": tokenizer.itos,
        },
        save_path,
    )
    print("Saved PPO policy model to", save_path)


if __name__ == "__main__":
    train_ppo()
