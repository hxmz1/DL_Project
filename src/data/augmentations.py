"""Text augmentations for training.

Applied only during training, not validation/test.
Preserves semantic meaning while adding diversity.
"""

from __future__ import annotations

import random
import re
from typing import Callable, Optional

import nltk
from nltk.corpus import wordnet as wn

# Download required NLTK data (run once)
try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)
try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4", quiet=True)


def synonym_replacement(text: str, n: int = 1, prob: float = 0.1) -> str:
    """Replace n words with synonyms using WordNet.

    Args:
        text: Input text.
        n: Maximum number of words to replace.
        prob: Probability of replacing each eligible word.

    Returns:
        Augmented text.
    """
    words = text.split()
    if len(words) == 0:
        return text

    new_words = words.copy()
    eligible_indices = [i for i, w in enumerate(words) if w.isalpha() and len(w) > 3]
    random.shuffle(eligible_indices)

    replaced = 0
    for idx in eligible_indices:
        if replaced >= n:
            break
        if random.random() > prob:
            continue

        word = words[idx]
        synsets = wn.synsets(word.lower())
        if not synsets:
            continue

        # Get synonyms
        synonyms = set()
        for syn in synsets:
            for lemma in syn.lemmas():
                syn_word = lemma.name().replace("_", " ")
                if syn_word.lower() != word.lower() and " " not in syn_word:
                    synonyms.add(syn_word)

        if synonyms:
            new_words[idx] = random.choice(list(synonyms))
            replaced += 1

    return " ".join(new_words)


def random_deletion(text: str, prob: float = 0.1) -> str:
    """Randomly delete words with probability prob.

    Args:
        text: Input text.
        prob: Probability of deleting each word.

    Returns:
        Augmented text.
    """
    words = text.split()
    if len(words) <= 1:
        return text

    new_words = [w for w in words if random.random() > prob]
    if not new_words:
        # Keep at least one word
        return random.choice(words)
    return " ".join(new_words)


def random_swap(text: str, n: int = 1) -> str:
    """Randomly swap n pairs of adjacent words.

    Args:
        text: Input text.
        n: Number of swaps.

    Returns:
        Augmented text.
    """
    words = text.split()
    if len(words) < 2:
        return text

    for _ in range(n):
        idx = random.randint(0, len(words) - 2)
        words[idx], words[idx + 1] = words[idx + 1], words[idx]

    return " ".join(words)


def random_insertion(text: str, n: int = 1, prob: float = 0.1) -> str:
    """Insert random synonyms into text.

    Args:
        text: Input text.
        n: Maximum insertions.
        prob: Probability per word.

    Returns:
        Augmented text.
    """
    words = text.split()
    if not words:
        return text

    for _ in range(n):
        if random.random() > prob:
            continue
        idx = random.randint(0, len(words) - 1)
        word = words[idx]

        # Get synonym
        synsets = wn.synsets(word.lower())
        if not synsets:
            continue

        synonyms = set()
        for syn in synsets:
            for lemma in syn.lemmas():
                syn_word = lemma.name().replace("_", " ")
                if syn_word.lower() != word.lower() and " " not in syn_word:
                    synonyms.add(syn_word)

        if synonyms:
            words.insert(idx, random.choice(list(synonyms)))

    return " ".join(words)


class TextAugmenter:
    """Composable text augmenter for training.

    Applies a configurable mix of augmentations.
    """

    def __init__(
        self,
        synonym_replacement_prob: float = 0.1,
        synonym_replacement_n: int = 1,
        random_deletion_prob: float = 0.1,
        random_swap_n: int = 1,
        random_insertion_prob: float = 0.1,
        random_insertion_n: int = 1,
    ):
        self.augmentations = []
        if synonym_replacement_prob > 0:
            self.augmentations.append(
                lambda t: synonym_replacement(t, n=synonym_replacement_n, prob=synonym_replacement_prob)
            )
        if random_deletion_prob > 0:
            self.augmentations.append(
                lambda t: random_deletion(t, prob=random_deletion_prob)
            )
        if random_swap_n > 0:
            self.augmentations.append(
                lambda t: random_swap(t, n=random_swap_n)
            )
        if random_insertion_prob > 0:
            self.augmentations.append(
                lambda t: random_insertion(t, n=random_insertion_n, prob=random_insertion_prob)
            )

    def __call__(self, text: str) -> str:
        if not text or not text.strip():
            return text
        # Apply each augmentation with some probability
        result = text
        for aug in self.augmentations:
            if random.random() < 0.5:  # 50% chance to apply each augmentation
                result = aug(result)
        return result


def get_training_augmentations(config: Optional[dict] = None) -> Optional[TextAugmenter]:
    """Create TextAugmenter from config.

    Args:
        config: Dict with augmentation parameters, or None for default.

    Returns:
        TextAugmenter instance, or None if no augmentations configured.
    """
    if config is None:
        config = {}

    aug_config = config.get("augmentations", {})
    if not aug_config.get("enabled", False):
        return None

    return TextAugmenter(
        synonym_replacement_prob=aug_config.get("synonym_replacement_prob", 0.1),
        synonym_replacement_n=aug_config.get("synonym_replacement_n", 1),
        random_deletion_prob=aug_config.get("random_deletion_prob", 0.1),
        random_swap_n=aug_config.get("random_swap_n", 1),
        random_insertion_prob=aug_config.get("random_insertion_prob", 0.1),
        random_insertion_n=aug_config.get("random_insertion_n", 1),
    )


def identity_transform(x):
    """Identity transform (no augmentation)."""
    return x