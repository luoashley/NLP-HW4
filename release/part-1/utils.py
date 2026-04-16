import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

# QWERTY keyboard neighbor map for common letters
QWERTY_NEIGHBORS = {
    'a': ['q', 's', 'z', 'w'],
    'b': ['v', 'g', 'h', 'n'],
    'c': ['x', 'd', 'f', 'v'],
    'd': ['s', 'e', 'r', 'f', 'c', 'x'],
    'e': ['w', 's', 'd', 'r'],
    'f': ['d', 'r', 't', 'g', 'v', 'c'],
    'g': ['f', 't', 'y', 'h', 'b', 'v'],
    'h': ['g', 'y', 'u', 'j', 'n', 'b'],
    'i': ['u', 'j', 'k', 'o'],
    'j': ['h', 'u', 'i', 'k', 'm', 'n'],
    'k': ['j', 'i', 'o', 'l', 'm'],
    'l': ['k', 'o', 'p'],
    'm': ['n', 'j', 'k'],
    'n': ['b', 'h', 'j', 'm'],
    'o': ['i', 'k', 'l', 'p'],
    'p': ['o', 'l'],
    'q': ['w', 'a'],
    'r': ['e', 'd', 'f', 't'],
    's': ['a', 'w', 'e', 'd', 'x', 'z'],
    't': ['r', 'f', 'g', 'y'],
    'u': ['y', 'h', 'j', 'i'],
    'v': ['c', 'f', 'g', 'b'],
    'w': ['q', 'a', 's', 'e'],
    'x': ['z', 's', 'd', 'c'],
    'y': ['t', 'g', 'h', 'u'],
    'z': ['a', 's', 'x'],
}


def introduce_typo(word):
    """Introduce a single typo into a word by replacing one character with a keyboard neighbor."""
    if len(word) < 3:
        return word
    # Only modify alphabetic characters
    alpha_indices = [i for i, c in enumerate(word) if c.lower() in QWERTY_NEIGHBORS]
    if not alpha_indices:
        return word
    idx = random.choice(alpha_indices)
    char = word[idx].lower()
    neighbor = random.choice(QWERTY_NEIGHBORS[char])
    # Preserve capitalization
    if word[idx].isupper():
        neighbor = neighbor.upper()
    return word[:idx] + neighbor + word[idx + 1:]


def get_synonym(word):
    """Return a wordnet synonym for the word, or None if not found."""
    synsets = wordnet.synsets(word)
    if not synsets:
        return None
    # Collect all lemma names across synsets
    synonyms = []
    for synset in synsets:
        for lemma in synset.lemmas():
            candidate = lemma.name().replace('_', ' ')
            if candidate.lower() != word.lower():
                synonyms.append(candidate)
    if not synonyms:
        return None
    return random.choice(synonyms)


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Transformation: Combined synonym replacement + typo introduction
    #
    # Strategy:
    #   1. Tokenize the text into words.
    #   2. For each word, with probability 0.15, attempt synonym replacement using WordNet.
    #      If no synonym is found, leave the word unchanged.
    #   3. For each word (after possible synonym replacement), with probability 0.1,
    #      introduce a single keyboard-neighbor typo (simulating realistic human typing errors).
    #   4. Detokenize back to a string.
    #
    # Reasonableness: Both transformations reflect real-world text variation:
    #   - Users naturally paraphrase using synonyms (e.g., "film" vs "movie", "great" vs "excellent").
    #   - Typos are extremely common in user-generated content like movie reviews on the web.
    # The label is preserved because neither synonym substitution nor minor typos change
    # the overall sentiment of a review.

    SYNONYM_PROB = 0.25   # probability of replacing a word with a synonym
    TYPO_PROB = 0.20      # probability of introducing a typo into a word

    words = word_tokenize(example["text"])
    new_words = []

    for word in words:
        new_word = word

        # Step 1: Attempt synonym replacement
        if random.random() < SYNONYM_PROB and word.isalpha():
            synonym = get_synonym(word)
            if synonym is not None:
                new_word = synonym

        # Step 2: Attempt typo introduction (on the possibly-replaced word)
        if random.random() < TYPO_PROB:
            # Only apply typos to single-token (no spaces) words
            if ' ' not in new_word:
                new_word = introduce_typo(new_word)

        new_words.append(new_word)

    detokenizer = TreebankWordDetokenizer()
    example["text"] = detokenizer.detokenize(new_words)

    ##### YOUR CODE ENDS HERE ######

    return example