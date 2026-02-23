RLHF-GPT: End-to-End RLHF Pipeline in PyTorch
============================================

This project is a minimal but complete implementation of **Reinforcement Learning from Human Feedback (RLHF)** for a small GPT-style language model, built entirely in PyTorch with simple, readable code.

It walks through the full RLHF stack:

1. Base GPT decoder (causal transformer language model)
2. Supervised Fine-Tuning (SFT) on instruction–response pairs
3. Reward model trained from human preference data
4. PPO policy optimization with KL penalty and repetition penalty
5. Evaluation comparing Base, SFT, and PPO policies

The code is designed to be:

- Small enough to understand in one sitting
- Modular: models, data, training, and evaluation are separate
- Data-driven: can use real datasets (Dolly, SHP) via JSONL files


Project Structure
-----------------

Located under:

- `/Users/suvo/Downloads/GPTRL/rlhf-gpt`

Key files and directories:

- `models/`
  - `gpt.py` — GPT decoder model:
    - Token + positional embeddings
    - Multi-head causal self-attention
    - MLP blocks with LayerNorm and residuals
    - Language modeling head
  - `reward_model.py` — Reward model:
    - Same transformer backbone as GPT
    - Final linear “value head” outputting a single scalar reward per sequence
- `utils/`
  - `dataset.py` — Data utilities:
    - `SimpleTokenizer`: minimal word-level tokenizer with special tokens `<bos>`, `<sep>`, `<eos>`, `<pad>`
    - `InstructionDataset`: packs prompt + response into one sequence and masks loss to response tokens only
  - `generation.py` — Generation utilities:
    - `generate_response`: given `model`, `tokenizer`, and `prompt`, generate response after `<sep>` using greedy decoding
  - `kl_divergence.py` — KL helper:
    - `kl_divergence_with_logits`: KL divergence between two distributions given their logits
- `training/`
  - `sft_trainer.py` — Supervised fine-tuning (SFT) trainer
  - `reward_trainer.py` — Reward model trainer
  - `ppo_trainer.py` — PPO policy optimization loop
  - `plot_metrics.py` — Optional plotting of saved training metrics
- `data/`
  - `sft.jsonl` — Instruction dataset (prompt/response), currently built from Databricks Dolly (subset)
  - `preferences.jsonl` — Preference dataset (prompt, chosen, rejected), currently built from Stanford SHP (subset)
- Root files:
  - `main.py` — Evaluation script comparing Base, SFT, and PPO models
  - `policy_model.pt` — Checkpoint of SFT policy
  - `reward_model.pt` — Checkpoint of reward model
  - `ppo_policy_model.pt` — Checkpoint of PPO-updated policy


1. Base GPT Model
-----------------

File: `models/gpt.py`

Config:

- `GPTConfig` specifies:
  - `vocab_size`
  - `block_size` (maximum sequence length)
  - `n_layer` (number of transformer blocks)
  - `n_head` (number of attention heads)
  - `n_embd` (embedding / hidden size)
  - `dropout`

Architecture:

- Token embeddings: `nn.Embedding(vocab_size, n_embd)`
- Positional embeddings: `nn.Embedding(block_size, n_embd)`
- Transformer blocks:
  - Multi-head self-attention with causal mask
  - MLP with GELU activation
  - Pre-LayerNorm + residual connections
- Output:
  - Final LayerNorm
  - LM head: `nn.Linear(n_embd, vocab_size)` producing logits

Forward:

- Input: `idx` of shape `(batch, seq_len)` with token IDs
- Optional: `targets` of same shape for training
- Output:
  - `logits` of shape `(batch, seq_len, vocab_size)`
  - `loss` (cross-entropy over next-token prediction) if `targets` is provided

The GPT model is used in three roles:

- Base language model
- SFT policy (after supervised fine-tuning)
- PPO policy (after RL optimization)


2. Tokenizer and Instruction Dataset
------------------------------------

File: `utils/dataset.py`

SimpleTokenizer:

- Word-level tokenization by whitespace
- Builds vocabulary from provided texts
- Reserves 4 special tokens:
  - `<bos>` — beginning of sequence
  - `<sep>` — separator between prompt and response
  - `<eos>` — end of sequence
  - `<pad>` — padding
- Methods:
  - `from_texts(texts)` — build tokenizer from list of strings
  - `from_state(stoi, itos)` — recreate tokenizer from stored vocab
  - `encode(text)` — returns list of integer token IDs
  - `decode(ids, skip_special=True)` — converts back to text

InstructionDataset:

- Input data format: list of dicts with keys:
  - `"prompt"`
  - `"response"`
- For each example, builds token sequence:

  `<bos> prompt_tokens <sep> response_tokens <eos> [pad ...]`

- Truncates at `block_size` if too long
- Pads with `<pad>` tokens if shorter than `block_size`

Loss masking:

- For each sequence, it returns:
  - `x`: input tokens (sequence[:-1])
  - `labels`: target tokens (sequence[1:]) with:
    - Tokens corresponding to the prompt (before the response) set to `-100`
    - Padding tokens set to `-100`
- The GPT cross-entropy loss ignores labels equal to `-100`, so the model learns only from the response tokens.


3. SFT: Supervised Fine-Tuning
-------------------------------

File: `training/sft_trainer.py`

Goal:

- Train the GPT model to follow instructions using supervised learning on prompt–response pairs.

Data loading:

- Uses `build_instruction_data()`:
  - Tries to load JSONL from:
    - `SFT_DATA_PATH` environment variable, or
    - `data/sft.jsonl`
  - Each line: `{"prompt": "...", "response": "..."}`
  - If no file is found or empty, falls back to a small built-in toy dataset.

Training:

- Builds tokenizer from all prompt/response texts.
- Constructs `InstructionDataset` and a `DataLoader`.
- Instantiates GPT with config such as:

  - `block_size = 64`
  - `n_layer = 2`, `n_head = 4`, `n_embd = 64` (small model)

- Optimizer: `AdamW` with `lr=3e-4`
- For each epoch:
  - Loop over batches:
    - Call `model(x, targets=labels)`
    - Backpropagate cross-entropy loss
  - Prints:

    `Epoch k average loss ...`

- At the end:
  - Prints initial and final loss
  - Saves checkpoint:

    - `policy_model.pt` containing:
      - `model_state`
      - `config` (GPTConfig as a dict)
      - `stoi` and `itos` for tokenizer

Metrics:

- After training, `sft_trainer.py` saves losses to:
  - `sft_metrics.pt` (for plotting)

How to run SFT:

```bash
cd /Users/suvo/Downloads/GPTRL/rlhf-gpt
python3 training/sft_trainer.py
```


4. Reward Model from Preferences
--------------------------------

Files:

- `models/reward_model.py`
- `training/reward_trainer.py`

Reward model:

- Uses the same GPTConfig and transformer blocks as the language model.
- Removes the LM head and adds:
  - `value_head = nn.Linear(n_embd, 1)`
- Forward:
  - Encodes the sequence with embeddings and transformer blocks.
  - Uses `pad_token_id` to find the last non-pad position in each sequence.
  - Takes the hidden state at that position and passes it through `value_head`.
  - Outputs a scalar reward per sequence.

Preference dataset:

- `PreferenceDataset` in `reward_trainer.py` expects a list of dicts with keys:
  - `"prompt"`
  - `"chosen"`
  - `"rejected"`
- Each pair is encoded as:

  `<bos> prompt_tokens <sep> response_tokens <eos> [pad ...]`

- It returns `(chosen_tensor, rejected_tensor)` sequences of equal length.

Data loading:

- `build_preference_data()`:
  - Tries JSONL from:
    - `PREF_DATA_PATH` env var, or
    - `data/preferences.jsonl`
  - Each line: `{"prompt": "...", "chosen": "...", "rejected": "..."}`.
  - If not found or empty, falls back to a small built-in toy preference dataset.

Training loss:

- Uses pairwise ranking loss:

  - For each batch of `(chosen, rejected)`:
    - Compute rewards `r_chosen`, `r_rejected`.
    - Loss: `L = -log σ(r_chosen − r_rejected)` averaged over the batch.

Training procedure:

- Loads tokenizer and GPTConfig from `policy_model.pt`.
- Builds `PreferenceDataset` and `DataLoader`.
- Optimizer: `AdamW` with `lr=1e-4`.
- Logs:
  - `Epoch k average loss ...`
  - Initial and final loss
  - Validation fraction where `r_chosen > r_rejected`
  - Reward distribution stats (mean, std, min, max)
- Saves:
  - `reward_model.pt` containing:
    - `model_state`
    - `config` (GPTConfig dict)
    - `pad_token_id`
    - `stoi`, `itos`

Metrics:

- Saves `reward_metrics.pt` with training losses.

How to run reward training:

```bash
cd /Users/suvo/Downloads/GPTRL/rlhf-gpt
python3 training/reward_trainer.py
```


5. PPO Policy Optimization
--------------------------

File: `training/ppo_trainer.py`

Goal:

- Fine-tune the SFT policy with RL so that it:
  - Maximizes the reward model’s score on generated outputs.
  - Stays close to the SFT policy using a KL penalty.
  - Avoids degenerate repetition via a repetition penalty.

Setup:

- Loads from disk:
  - SFT checkpoint `policy_model.pt`:
    - Used for both `policy` (trainable) and `ref_policy` (frozen reference).
  - Reward checkpoint `reward_model.pt`:
    - Used as frozen reward model.
  - Tokenizer and GPTConfig.

Prompts:

- Uses a small list of prompts (same style as SFT / preferences):

  - Translation, arithmetic, yes/no questions.

Episode generation:

- `generate_episode(...)`:
  - Build prefix: `<bos> prompt <sep>`
  - Autoregressively sample tokens from `policy`:
    - At each step:
      - Compute logits from `policy` and `ref_policy`.
      - Compute log-probs for both.
      - Sample next token from `policy` distribution.
      - Record:
        - The log-prob of the sampled token under `policy` (`logprobs_old`) for PPO.
        - Token-level KL divergence between `policy` and `ref_policy`.
      - Stop on `<eos>` or when reaching `block_size`.
  - Build full sequence, pad to `block_size`, and get reward from `reward_model`.
  - Compute:

    - `base_reward = reward_model_score`
    - `kl_mean` = mean KL over generated steps
    - `repetition_penalty` = function of longest run of identical tokens in the response:
      - If longest run ≤ 3, no penalty.
      - If longer, penalty = `(max_run − 3)`.
    - Total reward:

      `total_reward = base_reward − beta * kl_mean − gamma * repetition_penalty`

    where:

    - `beta` is KL penalty coefficient.
    - `gamma` is repetition penalty coefficient.

  - Returns episode dict containing:
    - Prompt, full token IDs, response IDs/text, `logprobs_old`, reward, `kl_mean`.

PPO update:

- `ppo_update(...)`:
  - Uses collected episodes for one PPO epoch.
  - Computes advantages:

    - `advantages = rewards − mean(rewards)`, normalized.

  - For each episode:
    - Recomputes log-probs of taken actions using current policy.
    - Computes ratio:

      `r_t = exp(logprob_new − logprob_old)`

    - Computes PPO clipped surrogate loss:

      `min(r_t * A, clip(r_t, 1−ε, 1+ε) * A)`

    - Adds entropy bonus to encourage exploration.
  - Takes an optimization step on `policy`.

Training loop:

- For multiple outer iterations:
  - Generate fresh episodes for all prompts.
  - Record mean reward and mean KL.
  - Run several PPO epochs on those episodes.
- Logs:
  - `Iteration k mean reward ... mean KL ...`
  - `PPO epoch loss ... entropy ...`
  - `Initial mean reward`, `Final mean reward`
  - `KL history [...]`
- Saves:
  - `ppo_policy_model.pt` with updated `policy` state, config, and tokenizer vocab.
- Metrics:
  - Saves `ppo_metrics.pt` with `mean_rewards` and `mean_kls`.

How to run PPO:

```bash
cd /Users/suvo/Downloads/GPTRL/rlhf-gpt
python3 training/ppo_trainer.py
```


6. Evaluation and Comparison
----------------------------

File: `main.py`

Purpose:

- Compare Base GPT, SFT, and PPO policies on:
  - Sample generations
  - Average reward (from the reward model)
  - KL divergence between PPO and SFT
  - Perplexity on the instruction dataset
  - Reward-based preference between PPO and SFT outputs

Steps:

- Loads all models:
  - Base GPT (randomly initialized with the same config)
  - SFT model (`policy_model.pt`)
  - PPO model (`ppo_policy_model.pt`)
  - Reward model (`reward_model.pt`)
  - Tokenizer and config.

Evaluations:

- Sample generations:
  - For a fixed set of prompts, prints responses from:
    - Base GPT
    - SFT
    - PPO
- Average reward:
  - For each model:
    - Generates responses to the prompts.
    - Wraps prompt+response into a full sequence.
    - Computes reward using `reward_model`.
    - Averages over prompts.
- KL(PPO || SFT):
  - For each prompt:
    - Feeds the same prompt sequence into PPO and SFT policies.
    - Computes KL between their output distributions.
    - Averages over prompts.
- Perplexity:
  - Uses `InstructionDataset` over the instruction data.
  - Computes token-level negative log-likelihood on response tokens.
  - Converts to perplexity for:
    - Base GPT
    - SFT
    - PPO
- Reward-model preferences (PPO vs SFT):
  - For each prompt:
    - Generates one response from SFT and one from PPO.
    - Scores both with the reward model.
    - Counts how often PPO’s sequence gets higher reward than SFT’s.

How to run evaluation:

```bash
cd /Users/suvo/Downloads/GPTRL/rlhf-gpt
python3 main.py
```


7. Metrics Plotting
-------------------

File: `training/plot_metrics.py`

- Optional utility for visualizing:
  - SFT training losses (`sft_metrics.pt`)
  - Reward model losses (`reward_metrics.pt`)
  - PPO mean rewards and KLs (`ppo_metrics.pt`)
- Uses matplotlib if installed; otherwise prints a message and exits.

How to run:

```bash
cd /Users/suvo/Downloads/GPTRL/rlhf-gpt
python3 training/plot_metrics.py
```


8. Running the Full RLHF Pipeline
---------------------------------

Typical sequence:

1. Install dependencies:

   - PyTorch
   - `datasets` (already installed during setup)
   - Optionally `matplotlib` for plotting.

2. Ensure data files exist:

   - `data/sft.jsonl` — SFT instruction data
   - `data/preferences.jsonl` — preference data

   These are already created from Dolly and SHP but can be replaced with your own.

3. Train SFT policy:

   ```bash
   cd /Users/suvo/Downloads/GPTRL/rlhf-gpt
   python3 training/sft_trainer.py
   ```

4. Train reward model:

   ```bash
   python3 training/reward_trainer.py
   ```

5. Run PPO:

   ```bash
   python3 training/ppo_trainer.py
   ```

6. Evaluate:

   ```bash
   python3 main.py
   ```

7. (Optional) Plot metrics:

   ```bash
   python3 training/plot_metrics.py
   ```


9. Notes and Limitations
------------------------

- Model size is intentionally small and not comparable to production LLMs.
- Tokenization is word-level and simplistic; for serious use, swap in a subword tokenizer (BPE, SentencePiece, etc.).
- Reward model and PPO behavior depend heavily on the quality and diversity of the datasets (`sft.jsonl`, `preferences.jsonl`).
- The repetition penalty and KL penalty are simple but illustrate common RLHF stabilization techniques.

