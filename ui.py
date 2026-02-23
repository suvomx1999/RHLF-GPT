import os
import sys

import torch
from flask import Flask, jsonify, request, send_from_directory

from models.gpt import GPT, GPTConfig
from models.reward_model import RewardModel
from utils.dataset import SimpleTokenizer
from utils.generation import generate_response


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_policy_checkpoint(path):
    ckpt = torch.load(path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    tokenizer = SimpleTokenizer.from_state(stoi=ckpt["stoi"], itos=ckpt["itos"])
    model = GPT(config)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, tokenizer, config


policy_ckpt_path = os.path.join(BASE_DIR, "policy_model.pt")
ppo_ckpt_path = os.path.join(BASE_DIR, "ppo_policy_model.pt")
reward_ckpt_path = os.path.join(BASE_DIR, "reward_model.pt")


sft_model, tokenizer, gpt_config = load_policy_checkpoint(policy_ckpt_path)


base_model = GPT(gpt_config)
base_model.to(device)
base_model.eval()


ppo_model = None
if os.path.exists(ppo_ckpt_path):
    ppo_model, _, _ = load_policy_checkpoint(ppo_ckpt_path)


reward_model = None
pad_token_id = None
if os.path.exists(reward_ckpt_path):
    reward_ckpt = torch.load(reward_ckpt_path, map_location=device)
    reward_config = GPTConfig(**reward_ckpt["config"])
    pad_token_id = reward_ckpt["pad_token_id"]
    reward_model = RewardModel(reward_config, pad_token_id)
    reward_model.load_state_dict(reward_ckpt["model_state"])
    reward_model.to(device)
    reward_model.eval()


def compute_reward(prompt, response):
    if reward_model is None or pad_token_id is None:
        return 0.0
    special = tokenizer.special_tokens
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response)
    seq = [special.bos] + prompt_ids + [special.sep] + response_ids + [special.eos]
    if len(seq) > gpt_config.block_size:
        seq = seq[: gpt_config.block_size]
    if len(seq) < gpt_config.block_size:
        seq = seq + [special.pad] * (gpt_config.block_size - len(seq))
    x = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        r = reward_model(x)
    return float(r.item())


def generate_chat(prompt, policy_type):
    if not prompt.strip():
        return "", 0.0
    if policy_type == "Base GPT":
        model = base_model
    elif policy_type == "SFT policy":
        model = sft_model
    elif policy_type == "PPO policy" and ppo_model is not None:
        model = ppo_model
    else:
        model = sft_model
    with torch.no_grad():
        response = generate_response(
            model,
            tokenizer,
            prompt,
            max_new_tokens=64,
            temperature=1.0,
            top_k=None,
            device=device,
        )
    reward = compute_reward(prompt, response)
    return response, reward


app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "web"),
    static_url_path="",
)


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data = request.get_json(force=True) or {}
    prompt = data.get("prompt", "")
    policy_type = data.get("policy_type", "SFT policy")
    response, reward = generate_chat(prompt, policy_type)
    return jsonify({"response": response, "reward": reward})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)

