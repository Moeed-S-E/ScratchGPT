import json
import os
from collections import Counter


class BPETokenizer:
    """Byte-Pair Encoding (BPE) subword tokenizer implemented from scratch."""

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, str] = {}
        self.char_to_id: dict[str, int] = {}
        self.vocab_size: int = 0

    @staticmethod
    def _get_pair_stats(ids: list[int]) -> Counter:
        """Count frequencies of all adjacent token pairs."""
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
        merged = []
        i = 0
        n = len(ids)
        p0, p1 = pair
        while i < n:
            if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text: str, target_vocab_size: int = 512, verbose: bool = True):
        """Train BPE merge rules from raw text up to `target_vocab_size`."""
        base_chars = sorted(list(set(text)))
        assert target_vocab_size >= len(base_chars), (
            f"target_vocab_size ({target_vocab_size}) must be >= base alphabet ({len(base_chars)})"
        )

        self.char_to_id = {ch: i for i, ch in enumerate(base_chars)}
        self.vocab = {i: ch for i, ch in enumerate(base_chars)}
        self.merges = {}

        ids = [self.char_to_id[ch] for ch in text]
        num_merges = target_vocab_size - len(base_chars)

        for step in range(num_merges):
            stats = self._get_pair_stats(ids)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_id = len(base_chars) + step

            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            if verbose and ((step + 1) % 100 == 0 or step == 0 or step == num_merges - 1):
                print(
                    f"Merge {step + 1:3d}/{num_merges}: "
                    f"{repr(self.vocab[best_pair[0]])} + {repr(self.vocab[best_pair[1]])} "
                    f"-> {repr(self.vocab[new_id])} (ID {new_id}, freq={stats[best_pair]:,})"
                )

        self.vocab_size = len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Encode a string into BPE subword token IDs."""
        ids = [self.char_to_id[ch] for ch in text]
        while len(ids) >= 2:
            stats = self._get_pair_stats(ids)
            # Pick the pair that was merged earliest during training
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge_pair(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode a list of BPE subword token IDs back into a string."""
        return "".join([self.vocab[i] for i in ids])

    def save(self, path: str = "tokenizer/bpe_512.json"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "char_to_id": self.char_to_id,
            "vocab": {str(k): v for k, v in self.vocab.items()},
            "merges": [[p[0], p[1], new_id] for p, new_id in self.merges.items()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str = "tokenizer/bpe_512.json") -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        tok.char_to_id = payload["char_to_id"]
        tok.vocab = {int(k): v for k, v in payload["vocab"].items()}
        tok.merges = {(m[0], m[1]): m[2] for m in payload["merges"]}
        tok.vocab_size = len(tok.vocab)
        return tok