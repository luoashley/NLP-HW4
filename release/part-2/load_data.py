import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

# Special decoder start token — T5's extra_id_0
DECODER_START_TOKEN = "<extra_id_0>"


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Dataset for the T5 text-to-SQL task.

        Uses the 'google-t5/t5-small' tokenizer for both encoder (NL) and
        decoder (SQL) sides. The decoder is primed with <extra_id_0> as a
        beginning-of-sequence token, which is an unused sentinel on the T5
        vocabulary and therefore a clean BOS signal.

        For the test split there are no ground-truth SQL queries, so only
        encoder inputs are stored.
        '''
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.encoder_inputs = []   # list of token-id tensors (NL side)
        self.decoder_inputs = []   # list of token-id tensors (SQL side, shifted right, starts with BOS)
        self.decoder_targets = []  # list of token-id tensors (SQL side, targets = decoder shifted left)
        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path  = os.path.join(data_folder, f'{split}.nl')
        sql_path = os.path.join(data_folder, f'{split}.sql') if split != 'test' else None

        nl_lines = load_lines(nl_path)
        sql_lines = load_lines(sql_path) if sql_path else [None] * len(nl_lines)

        bos_id = tokenizer.convert_tokens_to_ids(DECODER_START_TOKEN)
        eos_id = tokenizer.eos_token_id  # 1

        for nl, sql in zip(nl_lines, sql_lines):
            # Encode NL — tokenizer appends EOS automatically
            enc = tokenizer(nl, add_special_tokens=True)
            enc_ids = torch.tensor(enc['input_ids'], dtype=torch.long)
            self.encoder_inputs.append(enc_ids)

            if sql is not None:
                # Encode SQL without special tokens so we control BOS/EOS ourselves
                sql_ids_raw = tokenizer(sql, add_special_tokens=False)['input_ids']
                # decoder input  = [BOS] + sql_tokens
                # decoder target = sql_tokens + [EOS]
                dec_input  = torch.tensor([bos_id] + sql_ids_raw, dtype=torch.long)
                dec_target = torch.tensor(sql_ids_raw + [eos_id],  dtype=torch.long)
                self.decoder_inputs.append(dec_input)
                self.decoder_targets.append(dec_target)

    def __len__(self):
        return len(self.encoder_inputs)

    def __getitem__(self, idx):
        if self.split != 'test':
            return (self.encoder_inputs[idx],
                    self.decoder_inputs[idx],
                    self.decoder_targets[idx])
        else:
            return (self.encoder_inputs[idx],)


def normal_collate_fn(batch):
    '''
    Dynamic padding for train / dev batches.

    Returns:
        encoder_ids       : (B, T_enc)  — padded encoder token ids
        encoder_mask      : (B, T_enc)  — 1 for real tokens, 0 for padding
        decoder_inputs    : (B, T_dec)  — padded decoder input ids (starts with BOS)
        decoder_targets   : (B, T_dec)  — padded decoder target ids (ends with EOS)
        initial_decoder_inputs : (B, 1) — just the BOS token, used in greedy decode
    '''
    enc_ids, dec_inputs, dec_targets = zip(*batch)

    # Pad encoder
    encoder_ids  = pad_sequence(enc_ids,    batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # Pad decoder
    decoder_inputs  = pad_sequence(dec_inputs,  batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(dec_targets, batch_first=True, padding_value=PAD_IDX)

    # Initial decoder input = first token of each decoder_input (the BOS token)
    initial_decoder_inputs = decoder_inputs[:, :1]  # (B, 1)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def test_collate_fn(batch):
    '''
    Dynamic padding for test batches (no SQL targets).

    Returns:
        encoder_ids            : (B, T_enc)
        encoder_mask           : (B, T_enc)
        initial_decoder_inputs : (B, 1)
    '''
    # Each item in batch is a 1-tuple
    enc_ids = [item[0] for item in batch]

    encoder_ids  = pad_sequence(enc_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # BOS token id for t5-small extra_id_0
    # We need a tokenizer instance — instantiate a lightweight one
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
    bos_id = tokenizer.convert_tokens_to_ids(DECODER_START_TOKEN)
    initial_decoder_inputs = torch.full((len(enc_ids), 1), bos_id, dtype=torch.long)

    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn
    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader   = get_dataloader(test_batch_size, "dev")
    test_loader  = get_dataloader(test_batch_size, "test")
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x   = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y   = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x  = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x