import argparse
import os
import sys
import joblib
from datetime import datetime as dt

import torch
import torch.nn as nn
from objective import training_loss
import random
import numpy as np

from rdkit import RDLogger
from torch.optim import Adam, lr_scheduler

from models import Graph2Edits

from models.model_utils import CSVLogger, get_seq_edit_accuracy
from utils.datasets import RetroEditDataset, RetroEvalDataset
from utils.mol_features import ATOM_FDIM, BOND_FDIM
from utils.rxn_graphs import Vocab
from tqdm import tqdm

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)

DATE_TIME = dt.now().strftime('%Y-%m-%d--%H-%M-%S')
ROOT_DIR = './'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def build_model_config(args):
    model_config = {}
    if args.get('use_rxn_class', False):
        atom_fdim = ATOM_FDIM + 10
    else:
        atom_fdim = ATOM_FDIM
    model_config['n_atom_feat'] = atom_fdim
    if args.get('atom_message', False):
        model_config['n_bond_feat'] = BOND_FDIM
    else:
        model_config['n_bond_feat'] = atom_fdim + BOND_FDIM
    model_config['mpn_size'] = args['mpn_size']
    model_config['mlp_size'] = args['mlp_size']
    model_config['depth'] = args['depth']
    model_config['dropout_mlp'] = args['dropout_mlp']
    model_config['dropout_mpn'] = args['dropout_mpn']
    model_config['atom_message'] = args['atom_message']
    model_config['use_attn'] = args['use_attn']
    model_config['n_heads'] = args['n_heads']
    return model_config


def save_checkpoint(model, path, epoch):
    save_dict = {'state': model.state_dict()}
    if hasattr(model, 'get_saveables'):
        save_dict['saveables'] = model.get_saveables()
    name = f'epoch_{epoch + 1}.pt'
    save_file = os.path.join(path, name)
    torch.save(save_dict, save_file)
    torch.save(save_dict, os.path.join(path, 'best.pt'))


def train_epoch(args, epoch, model, train_data, optimizer):
    torch.cuda.empty_cache()
    model.train()
    train_loss = 0
    train_acc = 0

    pbar = tqdm(enumerate(train_data), total=len(train_data),
                desc=f"train epoch {epoch+1}/{args['epochs']}", dynamic_ncols=True)

    for batch_id, batch_data in pbar:
        if isinstance(batch_data, list):
            samples = batch_data
        else:
            samples = [batch_data]

        total_loss = 0.0
        total_acc = 0.0

        optimizer.zero_grad()

        for (graph_seq_tensors, seq_labels, seq_mask) in samples:
            seq_mask = seq_mask.to(DEVICE)

            seq_edit_scores_1 = model(graph_seq_tensors)
            seq_edit_scores_2 = model(graph_seq_tensors) if args['rdrop_alpha'] else None
            loss_i = training_loss(seq_edit_scores_1, seq_edit_scores_2, seq_labels, seq_mask, args)
            acc_i = get_seq_edit_accuracy(seq_edit_scores_1, seq_labels, seq_mask)

            (loss_i / len(samples)).backward()
            total_loss += loss_i.item()
            total_acc += acc_i

        nn.utils.clip_grad_norm_(model.parameters(), args['max_clip'])
        optimizer.step()

        train_loss += total_loss / len(samples)
        train_acc += total_acc / len(samples)

        pbar.set_postfix({
            "loss": f"{train_loss/(batch_id+1):.4f}",
            "acc": f"{train_acc/(batch_id+1):.4f}",
            "lr": optimizer.param_groups[0]["lr"],
        })

    train_loss = float('%.4f' % (train_loss/len(train_data)))
    train_acc = float('%.4f' % (train_acc/len(train_data)))
    print('\nepoch %d/%d, train loss: %.4f, train accuracy: %.4f' %
          (epoch + 1, args['epochs'], train_loss, train_acc))

    return train_loss, train_acc


def validate(model, valid_data):
    model.eval()
    total_accuracy = 0.0
    first_step_accuracy = 0.0
    with torch.no_grad():
        for batch_id, batch_data in tqdm(enumerate(valid_data), total=len(valid_data),
                                         desc="valid", dynamic_ncols=True):
            prod_smi_batch, edits_batch, edits_atom_batch, rxn_classes = batch_data
            for idx, prod_smi in enumerate(prod_smi_batch):
                if rxn_classes is None:
                    edits, edits_atom = model.predict(prod_smi)
                else:
                    edits, edits_atom = model.predict(
                        prod_smi, rxn_class=rxn_classes[idx])
                if edits == edits_batch[idx] and edits_atom == edits_atom_batch[idx]:
                    total_accuracy += 1.0
                if edits and edits[:1] == edits_batch[idx][:1] and edits_atom[:1] == edits_atom_batch[idx][:1]:
                    first_step_accuracy += 1.0
    valid_acc = float('%.4f' % (total_accuracy/len(valid_data)))
    valid_first_step_acc = float('%.4f' % (first_step_accuracy/len(valid_data)))
    return valid_acc, valid_first_step_acc


def main(args):
    if args['seed'] is not None:
        random.seed(args['seed'])
        np.random.seed(args['seed'])
        torch.manual_seed(args['seed'])
    if args.get('use_rxn_class', False):
        out_dir = os.path.join(ROOT_DIR, 'experiments',
                               args['dataset'], 'with_rxn_class', DATE_TIME)
    else:
        out_dir = os.path.join(ROOT_DIR, 'experiments',
                               args['dataset'], 'without_rxn_class', DATE_TIME)
    os.makedirs(out_dir, exist_ok=False)
    print("Run directory:", out_dir, flush=True)

    logs_filename = os.path.join(out_dir, 'logs.csv')
    csv_logger = CSVLogger(
        args=args,
        fieldnames=['epoch', 'train_acc', 'valid_acc',
                    'valid_first_step_acc', 'train_loss'],
        filename=logs_filename,
    )

    data_dir = os.path.join(ROOT_DIR, 'data', args['dataset'])
    bond_vocab_file = os.path.join(data_dir, 'train', 'bond_vocab.txt')
    atom_vocab_file = os.path.join(data_dir, 'train', 'atom_lg_vocab.txt')
    bond_vocab = Vocab(joblib.load(bond_vocab_file))
    atom_vocab = Vocab(joblib.load(atom_vocab_file))

    if args.get('use_rxn_class', False):
        train_dir = os.path.join(data_dir, 'train', 'with_rxn_class')
    else:
        train_dir = os.path.join(data_dir, 'train', 'without_rxn_class')
    eval_dir = os.path.join(data_dir, 'valid')

    train_dataset = RetroEditDataset(data_dir=train_dir)
    train_data = train_dataset.loader(
        batch_size=1, num_workers=args['num_workers'], shuffle=True)

    valid_dataset = RetroEvalDataset(
        data_dir=eval_dir, data_file='valid.file.kekulized',
        use_rxn_class=args['use_rxn_class'])
    valid_data = valid_dataset.loader(
        batch_size=1, num_workers=args['num_workers'])

    model_config = build_model_config(args)
    model = Graph2Edits(config=model_config, atom_vocab=atom_vocab,
                        bond_vocab=bond_vocab, device=DEVICE)
    print(f'Converting model to device: {DEVICE}')
    sys.stdout.flush()
    model.to(DEVICE)
    print("Param Count: ", sum([x.nelement()
          for x in model.parameters()]) / 10**6, "M")
    print()

    optimizer = Adam(model.parameters(), lr=args['lr'])
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=args['patience'],
        factor=args['factor'], threshold=args['thresh'], threshold_mode='abs')

    best_acc = 0
    for epoch in range(args['epochs']):
        now = dt.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f'[{now}] ===== Epoch {epoch+1}/{args["epochs"]} start =====')

        train_loss, train_acc = train_epoch(
            args, epoch, model, train_data, optimizer)
        valid_acc, valid_first_step_acc = validate(model, valid_data)

        scheduler.step(valid_acc)

        now = dt.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f'[{now}] epoch {epoch + 1}/{args["epochs"]}, '
              f'validation accuracy: {valid_acc:.4f}, '
              f'validation_first_acc: {valid_first_step_acc:.4f}')
        print('---------------------------------------------------------\n')

        row = {
            'epoch': str(epoch + 1),
            'train_acc': str(train_acc),
            'valid_acc': str(valid_acc),
            'valid_first_step_acc': str(valid_first_step_acc),
            'train_loss': str(train_loss),
        }
        csv_logger.writerow(row)

        if valid_acc >= best_acc:
            print(f'Best eval accuracy so far. Saving best model from '
                  f'epoch {epoch + 1} (acc={valid_acc})')
            print('---------------------------------------------------------\n')
            save_checkpoint(model, out_dir, epoch)
            best_acc = valid_acc

    csv_logger.close()
    print('Experiment finished!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='uspto_50k')
    parser.add_argument('--use_rxn_class', default=False, action='store_true')
    parser.add_argument('--atom_message', default=False, action='store_true')
    parser.add_argument('--use_attn', default=False, action='store_true',
                        help='Use Global_Attention on top of MPN encoder')
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--mpn_size', type=int, default=256)
    parser.add_argument('--depth', type=int, default=10)
    parser.add_argument('--dropout_mpn', type=float, default=0.15)
    parser.add_argument('--mlp_size', type=int, default=512)
    parser.add_argument('--dropout_mlp', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=1e-3)

    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--factor', type=float, default=0.8)
    parser.add_argument('--thresh', type=float, default=0.01)
    parser.add_argument('--max_clip', type=int, default=10)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--objective', choices=['paper', 'legacy'], default='paper')
    parser.add_argument('--num_workers', type=int, default=6)

    parser.add_argument('--label_smoothing', type=float, default=0.2)
    parser.add_argument('--rdrop_alpha', type=float, default=1.0)

    parser.add_argument('--rdrop_mode', type=str, default='focused',
                        choices=['focused', 'standard', 'full'],
                        help='focused: FoRD; standard: R-Drop control; full: replace focused KL only')
    parser.add_argument('--focused_temperature', type=float, default=2.0)
    parser.add_argument('--focused_topk', type=int, default=8,
                        help='Top-k for focused KL (default: 8)')
    parser.add_argument('--focused_topk_weight', type=float, default=1.0)
    parser.add_argument('--focused_gold_weight', type=float, default=0.3,
                        help='Weight for gold reinforcement (-log P(gold))')
    parser.add_argument('--focused_margin_weight', type=float, default=0.3,
                        help='Weight for margin loss (gold > top1_wrong + margin)')
    parser.add_argument('--focused_margin', type=float, default=0.1,
                        help='Margin size (small to avoid mode collapse)')
    parser.add_argument('--focused_path_weight', type=float, default=0.3)
    parser.add_argument('--focused_first_step_boost', type=float, default=2.0)
    parser.add_argument('--focused_path_length_penalty', type=float, default=0.6)

    args = parser.parse_args().__dict__
    if args['focused_temperature'] <= 0 or args['focused_topk'] < 1:
        parser.error('Temperature and top-k must be positive.')
    main(args)
