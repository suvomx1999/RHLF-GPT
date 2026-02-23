from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset


@dataclass
class SpecialTokens:
    bos: int
    sep: int
    eos: int
    pad: int


class SimpleTokenizer:
    def __init__(
        self,
        stoi: Dict[str, int],
        itos: Dict[int, str],
        special_tokens: SpecialTokens,
    ) -> None:
        self.stoi = stoi
        self.itos = itos
        self.special_tokens = special_tokens

    @classmethod
    def from_texts(cls, texts: Sequence[str]) -> "SimpleTokenizer":
        special = ["<bos>", "<sep>", "<eos>", "<pad>"]
        stoi: Dict[str, int] = {}
        itos: Dict[int, str] = {}
        for i, token in enumerate(special):
            stoi[token] = i
            itos[i] = token
        idx = len(special)
        for text in texts:
            for word in text.strip().split():
                if word not in stoi:
                    stoi[word] = idx
                    itos[idx] = word
                    idx += 1
        special_tokens = SpecialTokens(
            bos=stoi["<bos>"],
            sep=stoi["<sep>"],
            eos=stoi["<eos>"],
            pad=stoi["<pad>"],
        )
        return cls(stoi=stoi, itos=itos, special_tokens=special_tokens)

    @classmethod
    def from_state(
        cls, stoi: Dict[str, int], itos: Dict[int, str]
    ) -> "SimpleTokenizer":
        special_tokens = SpecialTokens(
            bos=stoi["<bos>"],
            sep=stoi["<sep>"],
            eos=stoi["<eos>"],
            pad=stoi["<pad>"],
        )
        return cls(stoi=stoi, itos=itos, special_tokens=special_tokens)

    def encode(self, text: str) -> List[int]:
        tokens: List[int] = []
        for word in text.strip().split():
            idx = self.stoi.get(word)
            if idx is None:
                idx = self.special_tokens.pad
            tokens.append(idx)
        return tokens

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        words: List[str] = []
        for i in ids:
            token = self.itos.get(int(i), "")
            if not token:
                continue
            if skip_special and token.startswith("<") and token.endswith(">"):
                continue
            words.append(token)
        return " ".join(words).strip()


class InstructionDataset(Dataset):
    def __init__(
        self,
        data: Sequence[Dict[str, str]],
        tokenizer: SimpleTokenizer,
        block_size: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.special = tokenizer.special_tokens
        self.examples: List[Tuple[List[int], int]] = []

        for item in data:
            prompt = item["prompt"]
            response = item["response"]
            prompt_ids = self.tokenizer.encode(prompt)
            response_ids = self.tokenizer.encode(response)

            seq: List[int] = (
                [self.special.bos]
                + prompt_ids
                + [self.special.sep]
                + response_ids
                + [self.special.eos]
            )

            if len(seq) > block_size:
                seq = seq[:block_size]

            response_start_index = 1 + len(prompt_ids) + 1
            if response_start_index >= len(seq):
                response_start_index = len(seq) - 1

            if len(seq) < block_size:
                pad_len = block_size - len(seq)
                seq = seq + [self.special.pad] * pad_len

            self.examples.append((seq, response_start_index))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq, response_start_index = self.examples[idx]
        seq_t = torch.tensor(seq, dtype=torch.long)
        x = seq_t[:-1]
        y = seq_t[1:]
        labels = y.clone()

        response_start_in_y = max(response_start_index - 1, 0)
        if response_start_in_y > 0:
            labels[:response_start_in_y] = -100

        labels[y == self.special.pad] = -100

        return x, labels
