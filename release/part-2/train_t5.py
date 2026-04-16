import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import (initialize_model, initialize_optimizer_and_scheduler,
                      save_model, load_model_from_checkpoint, setup_wandb, mkdir)
from transformers import GenerationConfig, T5TokenizerFast
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

# ── generation settings ─────────────────────────────────────────────────────
MAX_GEN_LEN  = 256   # max tokens to generate per query
NUM_BEAMS    = 5     # beam search width (greedy if set to 1)


def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true',
                        help="Whether to finetune T5 (pretrained) or train from scratch")

    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"])
    parser.add_argument('--learning_rate', type=float, default=5e-4,
                        help="Learning rate. Recommended: ~5e-4 for fine-tuning, ~1e-3 for scratch")
    parser.add_argument('--weight_decay', type=float, default=0.01)

    parser.add_argument('--scheduler_type', type=str, default="linear",
                        choices=["none", "cosine", "linear"])
    parser.add_argument('--num_warmup_epochs', type=int, default=1,
                        help="Warm-up epochs for LR scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=15,
                        help="Maximum training epochs")
    parser.add_argument('--patience_epochs', type=int, default=5,
                        help="Early-stopping patience (epochs without dev F1 improvement)")

    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--experiment_name', type=str, default='experiment')

    # Data hyperparameters
    parser.add_argument('--batch_size',      type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=32)

    # Evaluation frequency (set >1 to skip generation-based eval some epochs for speed)
    parser.add_argument('--eval_every', type=int, default=1,
                        help="Run full generation-based eval every N epochs (loss-only otherwise)")

    args = parser.parse_args()
    return args


# ── training loop ────────────────────────────────────────────────────────────

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    mkdir(os.path.join('results'))
    mkdir(os.path.join('records'))

    gt_sql_path      = os.path.join('data', 'dev.sql')
    gt_record_path   = os.path.join('records', 'ground_truth_dev.pkl')
    model_sql_path   = os.path.join('results', f't5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_dev.pkl')

    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss = {tr_loss:.4f}")

        # Always compute loss; only run generation-based eval every eval_every epochs
        run_gen_eval = ((epoch + 1) % args.eval_every == 0)
        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
            args, model, dev_loader,
            gt_sql_path, model_sql_path,
            gt_record_path, model_record_path,
            run_generation=run_gen_eval,
        )

        if run_gen_eval:
            print(f"Epoch {epoch}: Dev loss={eval_loss:.4f}  F1={record_f1:.4f}  "
                  f"RecEM={record_em:.4f}  SQLEM={sql_em:.4f}  ErrRate={error_rate*100:.1f}%")
        else:
            print(f"Epoch {epoch}: Dev loss={eval_loss:.4f}  (skipping generation eval this epoch)")

        if args.use_wandb:
            wandb.log({
                'train/loss':    tr_loss,
                'dev/loss':      eval_loss,
                'dev/record_f1': record_f1,
                'dev/record_em': record_em,
                'dev/sql_em':    sql_em,
                'dev/error_rate': error_rate,
            }, step=epoch)

        # Track best model by F1 (or by loss if generation eval skipped)
        improved = record_f1 > best_f1 if run_gen_eval else False
        if improved:
            best_f1 = record_f1
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)
        if improved:
            save_model(checkpoint_dir, model, best=True)

        if epochs_since_improvement >= args.patience_epochs:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience_epochs} epochs)")
            break


def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss   = 0.0
    total_tokens = 0
    criterion    = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        encoder_input   = encoder_input.to(DEVICE)
        encoder_mask    = encoder_mask.to(DEVICE)
        decoder_input   = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss    = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            num_tokens    = non_pad.sum().item()
            total_loss   += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens


def eval_epoch(args, model, dev_loader,
               gt_sql_path, model_sql_path,
               gt_record_path, model_record_path,
               run_generation=True):
    '''
    Evaluate the model on the dev set.

    When run_generation=True, performs autoregressive decoding to produce SQL
    strings, executes them on the DB, and computes F1/EM metrics.
    When run_generation=False, only computes teacher-forced cross-entropy loss
    (much faster — useful for mid-training monitoring).
    '''
    model.eval()
    criterion    = nn.CrossEntropyLoss()
    total_loss   = 0.0
    total_tokens = 0

    all_generated_sql = []

    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

    with torch.no_grad():
        for encoder_input, encoder_mask, decoder_input, decoder_targets, init_dec in dev_loader:
            encoder_input   = encoder_input.to(DEVICE)
            encoder_mask    = encoder_mask.to(DEVICE)
            decoder_input   = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)

            # ── teacher-forced loss ──
            logits  = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )['logits']
            non_pad      = decoder_targets != PAD_IDX
            loss         = criterion(logits[non_pad], decoder_targets[non_pad])
            num_tokens   = non_pad.sum().item()
            total_loss  += loss.item() * num_tokens
            total_tokens += num_tokens

            # ── autoregressive generation (optional) ──
            if run_generation:
                generated = model.generate(
                    input_ids=encoder_input,
                    attention_mask=encoder_mask,
                    max_new_tokens=256,
                    num_beams=NUM_BEAMS,
                    early_stopping=True,
                )
                # Decode, skipping special tokens
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                all_generated_sql.extend(decoded)

    avg_loss = total_loss / max(total_tokens, 1)

    if not run_generation:
        return avg_loss, 0.0, 0.0, 0.0, 0.0

    # Save SQL and records, then compute metrics
    save_queries_and_records(all_generated_sql, model_sql_path, model_record_path)
    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_path, model_sql_path, gt_record_path, model_record_path
    )
    error_rate = sum(1 for m in error_msgs if m) / max(len(error_msgs), 1)

    return avg_loss, record_f1, record_em, sql_em, error_rate


def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    Run inference on the test set and save SQL + records for submission.
    '''
    model.eval()
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
    all_generated_sql = []

    with torch.no_grad():
        for encoder_input, encoder_mask, init_dec in tqdm(test_loader, desc="Test inference"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask  = encoder_mask.to(DEVICE)

            generated = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_new_tokens=256,
                num_beams=NUM_BEAMS,
                early_stopping=True,
            )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            all_generated_sql.extend(decoded)

    mkdir(os.path.dirname(model_sql_path))
    mkdir(os.path.dirname(model_record_path))
    save_queries_and_records(all_generated_sql, model_sql_path, model_record_path)
    print(f"Test inference complete. Saved {len(all_generated_sql)} queries to {model_sql_path}")


def main():
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Load data and model
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {total_params:,} total params, {trainable_params:,} trainable")
    print(f"Training on device: {DEVICE}")
    print(f"Mode: {'fine-tuning' if args.finetune else 'training from scratch'}")

    # Train
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate best checkpoint
    model = load_model_from_checkpoint(args, best=True)
    model.eval()

    model_type = 'ft' if args.finetune else 'scr'
    experiment_name = args.experiment_name
    mkdir('results')
    mkdir('records')

    # ── Dev set final eval ────────────────────────────────────────────────
    gt_sql_path       = os.path.join('data', 'dev.sql')
    gt_record_path    = os.path.join('records', 'ground_truth_dev.pkl')
    model_sql_path    = os.path.join('results', f't5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{experiment_name}_dev.pkl')

    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
        args, model, dev_loader,
        gt_sql_path, model_sql_path, gt_record_path, model_record_path,
        run_generation=True,
    )
    print(f"\nDev Results → Loss={dev_loss:.4f}  F1={dev_record_f1:.4f}  "
          f"RecEM={dev_record_em:.4f}  SQLEM={dev_sql_em:.4f}  "
          f"ErrRate={dev_error_rate*100:.1f}%")

    # ── Test set inference ────────────────────────────────────────────────
    # Submission file names must match the required format
    test_sql_path    = os.path.join('results', f't5_{model_type}_experiment_test.sql')
    test_record_path = os.path.join('records', f't5_{model_type}_experiment_test.pkl')
    test_inference(args, model, test_loader, test_sql_path, test_record_path)


if __name__ == "__main__":
    main()