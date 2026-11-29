"""32k Byte-Level BPE Tokenizer for Sentiment140 tweets (Track 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
USER_TOKEN = "<USER>"
URL_TOKEN = "<URL>"
EMPTY_TOKEN = "<EMPTY>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
    URL_TOKEN,
    EMPTY_TOKEN,
)


class TweetBPETokenizer:
    """Byte-level BPE tokenizer trained strictly on Sentiment140 training tweets.

    Special token IDs are fixed as:
      0: <PAD>
      1: <UNK>
      2: <USER>
      3: <URL>
      4: <EMPTY>
    """

    SPECIAL_TOKENS = list(SPECIAL_TOKENS)

    def __init__(
        self,
        vocab_size: int = 32_000,
        min_frequency: int = 3,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self._target_vocab_size = int(vocab_size)
        self.min_frequency = int(min_frequency)

        if tokenizer is None:
            tok = Tokenizer(BPE(unk_token=UNK_TOKEN))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            self.tokenizer = tok
            self.pad_id = 0
            self.unk_id = 1
            self.empty_id = 4
        else:
            self.tokenizer = tokenizer
            pad_id = tokenizer.token_to_id(PAD_TOKEN)
            unk_id = tokenizer.token_to_id(UNK_TOKEN)
            empty_id = tokenizer.token_to_id(EMPTY_TOKEN)
            self.pad_id = 0 if pad_id is None else int(pad_id)
            self.unk_id = 1 if unk_id is None else int(unk_id)
            self.empty_id = self.unk_id if empty_id is None else int(empty_id)

    @property
    def vocab_size(self) -> int:
        size = self.tokenizer.get_vocab_size()
        return int(size) if size > 0 else self._target_vocab_size

    def __len__(self) -> int:
        return self.vocab_size

    def train(self, texts: Iterable[str]) -> TweetBPETokenizer:
        """Train BPE vocabulary strictly on training texts."""
        tok = Tokenizer(BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        initial_alphabet = (
            pre_tokenizers.ByteLevel.alphabet()
            if self._target_vocab_size >= 512
            else []
        )
        trainer = BpeTrainer(
            vocab_size=self._target_vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=initial_alphabet,
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)

        pad_id = tok.token_to_id(PAD_TOKEN)
        unk_id = tok.token_to_id(UNK_TOKEN)
        empty_id = tok.token_to_id(EMPTY_TOKEN)
        if pad_id != 0 or unk_id != 1:
            raise RuntimeError(
                f"Expected pad_id=0 and unk_id=1 after BPE training, "
                f"got pad_id={pad_id}, unk_id={unk_id}"
            )

        self.tokenizer = tok
        self.pad_id = int(pad_id)
        self.unk_id = int(unk_id)
        self.empty_id = self.unk_id if empty_id is None else int(empty_id)
        return self

    def save(self, path: str | Path) -> Path:
        """Persist tokenizer JSON to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(out_path))
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TweetBPETokenizer:
        """Reload tokenizer from a saved JSON file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        tok = Tokenizer.from_file(str(in_path))
        return cls(vocab_size=tok.get_vocab_size(), tokenizer=tok)

    def encode(self, text: str, max_length: int = 96) -> list[int]:
        """Encode a single preprocessed tweet to truncated token IDs (non-empty)."""
        ids = self.tokenizer.encode(text).ids[:max_length]
        return ids if ids else [self.empty_id]

    def encode_batch(
        self,
        texts: Sequence[str],
        max_length: int = 96,
        chunk_size: int = 100_000,
    ) -> list[list[int]]:
        """Encode a batch of preprocessed tweets in chunks to truncated token IDs."""
        total = len(texts)
        if total == 0:
            return []

        fallback = [self.empty_id]
        result: list[list[int]] = []
        for start in range(0, total, chunk_size):
            chunk = list(texts[start : start + chunk_size])
            encodings = self.tokenizer.encode_batch(chunk)
            for enc in encodings:
                ids = enc.ids[:max_length]
                result.append(ids if ids else list(fallback))
        return result

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        return self.tokenizer.decode(
            list(ids), skip_special_tokens=skip_special_tokens
        )
