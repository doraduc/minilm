# minilm/tokenizer.py

import re
import json
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


class BPETokenizer:


    # Special tokens every language model needs
    PAD_TOKEN   = "<pad>"    # padding sequences to equal length
    UNK_TOKEN   = "<unk>"    # unknown characters not in vocab
    BOS_TOKEN   = "<bos>"    # beginning of sequence
    EOS_TOKEN   = "<eos>"    # end of sequence

    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = vocab_size
        self.merges: Dict[Tuple[str, str], str] = {}  # pair → merged token
        self.vocab: Dict[str, int] = {}               # token → id
        self.inverse_vocab: Dict[int, str] = {}       # id → token
        self._trained = False

    def _build_initial_vocab(self, corpus: str) -> Dict[str, int]:
    
        word_freqs = defaultdict(int)
        for word in corpus.split():
            # Represent word as space-separated chars + end marker
            word_freqs[' '.join(list(word)) + ' </w>'] += 1
        return word_freqs

    def _get_pair_frequencies(
        self, word_freqs: Dict[str, int]
    ) -> Dict[Tuple[str, str], int]:
        pair_freqs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair_freqs[(symbols[i], symbols[i + 1])] += freq
        return pair_freqs

    def _merge_pair(
        self,
        pair: Tuple[str, str],
        word_freqs: Dict[str, int]
    ) -> Dict[str, int]:
   
        new_word_freqs = {}
        bigram = re.escape(' '.join(pair))
        pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        merged = ''.join(pair)

        for word, freq in word_freqs.items():
            new_word = pattern.sub(merged, word)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def train(self, corpus: str, verbose: bool = True) -> None:
      
        if verbose:
            print(f"Training BPE tokenizer, target vocab size: {self.vocab_size}")

        # Initialize special tokens first — they always get IDs 0-3
        special_tokens = [
            self.PAD_TOKEN, self.UNK_TOKEN,
            self.BOS_TOKEN, self.EOS_TOKEN
        ]
        self.vocab = {tok: i for i, tok in enumerate(special_tokens)}

        # Build initial character-level vocabulary
        word_freqs = self._build_initial_vocab(corpus)

        # Add all initial characters to vocab
        for word in word_freqs:
            for symbol in word.split():
                if symbol not in self.vocab:
                    self.vocab[symbol] = len(self.vocab)

        if verbose:
            print(f"  Initial vocab size: {len(self.vocab)} characters")

        # Iteratively merge the most frequent pair
        n_merges = self.vocab_size - len(self.vocab)
        for merge_idx in range(n_merges):
            pair_freqs = self._get_pair_frequencies(word_freqs)

            if not pair_freqs:
                break

            # The best pair is simply the most frequent one
            best_pair = max(pair_freqs, key=pair_freqs.get)
            best_freq = pair_freqs[best_pair]

            # no point making tokens for uncommon combos
            if best_freq < 2:
                break

            # Apply the merge everywhere in the corpus
            word_freqs = self._merge_pair(best_pair, word_freqs)

            # Recording this merge for use during encoding
            merged_token = ''.join(best_pair)
            self.merges[best_pair] = merged_token
            self.vocab[merged_token] = len(self.vocab)

            if verbose and (merge_idx + 1) % 500 == 0:
                print(f"  Merge {merge_idx+1}/{n_merges}: "
                      f"'{best_pair[0]}' + '{best_pair[1]}' → "
                      f"'{merged_token}' (freq={best_freq})")

        # Building the inverse mapping for decoding
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        self._trained = True

        if verbose:
            print(f"  Final vocab size: {len(self.vocab)}")

    def _tokenize_word(self, word: str) -> List[str]:
   
        # Representing word as individual characters + end marker
        tokens = list(word) + ['</w>']
        tokens = ' '.join(tokens).split()

        # Earlier merges (more frequent) takes priority
        for pair, merged in self.merges.items():
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                    tokens = tokens[:i] + [merged] + tokens[i + 2:]
                else:
                    i += 1

        return tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Convert text → list of token IDs.
        This is what gets fed into the model.
        """
        assert self._trained, "Call .train() before .encode()"

        ids = []
        if add_special_tokens:
            ids.append(self.vocab[self.BOS_TOKEN])

        for word in text.split():
            word_tokens = self._tokenize_word(word)
            for token in word_tokens:
                # Fall back to UNK for truly unseen tokens
                ids.append(self.vocab.get(token, self.vocab[self.UNK_TOKEN]))

        if add_special_tokens:
            ids.append(self.vocab[self.EOS_TOKEN])

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
 
        tokens = []
        for id_ in ids:
            token = self.inverse_vocab.get(id_, self.UNK_TOKEN)
            if skip_special_tokens and token in [
                self.PAD_TOKEN, self.UNK_TOKEN,
                self.BOS_TOKEN, self.EOS_TOKEN
            ]:
                continue
            tokens.append(token)

        text = ''.join(tokens).replace('</w>', ' ').strip()
        return text

    def save(self, path: str) -> None:
        """Save trained tokenizer to disk."""
        data = {
            'vocab_size': self.vocab_size,
            'vocab': self.vocab,
            'merges': {f"{a}|||{b}": v for (a, b), v in self.merges.items()}
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load a trained tokenizer from disk."""
        with open(path, 'r') as f:
            data = json.load(f)
        tok = cls(vocab_size=data['vocab_size'])
        tok.vocab = data['vocab']
        tok.merges = {
            tuple(k.split('|||')): v
            for k, v in data['merges'].items()
        }
        tok.inverse_vocab = {v: k for k, v in tok.vocab.items()}
        tok._trained = True
        return tok

    @property
    def pad_id(self) -> int:
        return self.vocab[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.vocab[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.vocab[self.EOS_TOKEN]

    def __len__(self) -> int:
        return len(self.vocab)
