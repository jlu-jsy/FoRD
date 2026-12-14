import numpy as np
import csv
import os
import argparse
import joblib
from tqdm import tqdm
import torch
from rdkit import Chem, RDLogger

from models import Graph2Edits, BeamSearch

from datetime import datetime

lg = RDLogger.logger()
lg.setLevel(4)

ROOT_DIR = './'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='USPTO_50k',
                        help='dataset: USPTO_50k or USPTO_full')
    parser.add_argument("--use_rxn_class", default=False,
                        action='store_true', help='Whether to use rxn_class')
    parser.add_argument('--experiments', type=str, required=True,
                        help='Name of edits prediction experiment')
    parser.add_argument('--beam_size', type=int,
                        default=10, help='Beam search width')
    parser.add_argument('--max_steps', type=int, default=9,
                        help='maximum number of edit steps')
    parser.add_argument('--split', choices=['valid', 'test'], default='valid')
    parser.add_argument('--length_penalty', type=float, default=0.1,
                        help='Inference exponent alpha; use 0 for the baseline.')
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--step_beam_size', type=int, default=10,
                    help='Number of candidate edits expanded per path at each step')

    args = parser.parse_args()
    args.dataset = args.dataset.lower()
    if min(args.beam_size, args.step_beam_size, args.max_steps) < 1 or args.length_penalty < 0:
        parser.error('Beam sizes and steps must be positive; alpha must be nonnegative.')

    data_dir = os.path.join(ROOT_DIR, 'data', args.dataset, args.split)
    test_file = os.path.join(data_dir, f'{args.split}.file.kekulized')
    test_data = joblib.load(test_file)
    if args.use_rxn_class:
        exp_dir = os.path.join(
            ROOT_DIR, 'experiments', f'{args.dataset}', 'with_rxn_class', f'{args.experiments}')
    else:
        exp_dir = os.path.join(
            ROOT_DIR, 'experiments', f'{args.dataset}', 'without_rxn_class', f'{args.experiments}')

    checkpoint = torch.load(
        os.path.join(exp_dir, args.checkpoint),
        weights_only=False,
        map_location=DEVICE)

    config = checkpoint['saveables']

    model = Graph2Edits(**config, device=DEVICE)
    model.load_state_dict(checkpoint['state'])
    model.to(DEVICE)
    model.eval()

    top_k = np.zeros(args.beam_size)
    if not len(test_data):
        raise ValueError('Empty evaluation split.')
    cutoffs = [k for k in (1, 3, 5, 10) if k <= args.beam_size]
    reciprocal = 0.
    beam_model = BeamSearch(
        model=model,
        step_beam_size=args.step_beam_size,
        beam_size=args.beam_size,
        use_rxn_class=args.use_rxn_class,
        length_penalty=args.length_penalty)

    print(f'Beam search: beam_size={args.beam_size}, '
          f'length_penalty={args.length_penalty}')

    p_bar = tqdm(range(len(test_data)))

    run_ts = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
    out_dir = os.path.join(
        ROOT_DIR, "eval", args.dataset,
        "with_rxn_class" if args.use_rxn_class else "without_rxn_class",
        "checkpoint_" + args.experiments,
        args.split, run_ts
    )
    os.makedirs(out_dir, exist_ok=True)

    pred_file = os.path.join(out_dir, f"pred_results_{run_ts}.txt")
    file_num = 1
    while os.path.exists(pred_file):
        pred_file = os.path.join(out_dir, f"pred_results_{run_ts}_{file_num}.txt")
        file_num += 1

    with open(pred_file, 'a') as fp:
        fp.write(f"# Config: beam_size={args.beam_size}, "
                 f"max_steps={args.max_steps}, "
                 f"length_penalty={args.length_penalty}\n\n")

        for idx in p_bar:
            rxn_data = test_data[idx]
            rxn_smi = rxn_data.rxn_smi
            rxn_class = rxn_data.rxn_class


            r, p = rxn_smi.split('>>')
            r_mol = Chem.MolFromSmiles(r)
            [a.ClearProp('molAtomMapNumber') for a in r_mol.GetAtoms()]
            r_mol = Chem.MolFromSmiles(Chem.MolToSmiles(r_mol))
            r_smi = Chem.MolToSmiles(r_mol, isomericSmiles=True)
            r_set = set(r_smi.split('.'))

            with torch.no_grad():
                top_k_results = beam_model.run_search(
                    prod_smi=p,
                    max_steps=args.max_steps,
                    rxn_class=rxn_class)

            fp.write(f'({idx}) {rxn_smi}\n')

            beam_matched = False
            for beam_idx, path in enumerate(top_k_results):
                pred_smi = path['final_smi']
                prob = path['prob']
                pred_set = set(pred_smi.split('.'))
                correct = pred_set == r_set

                str_edits = '|'.join(f'({str(edit)};{p})'for edit, p in zip(
                    path['rxn_actions'], path['edits_prob']))

                fp.write(
                    f'{beam_idx} prediction_is_correct:{correct} '
                    f'probability:{prob} {pred_smi} {str_edits}\n')
                if correct and not beam_matched:
                    top_k[beam_idx] += 1
                    if beam_idx < 10:
                        reciprocal += 1 / (beam_idx + 1)
                    beam_matched = True

            fp.write('\n')
            p_bar.set_postfix(top1=top_k[0] / (idx + 1))

    n = len(test_data)
    summary = dict(split=args.split, checkpoint=args.checkpoint, reactions=n,
                   beam=args.beam_size, expansion=args.step_beam_size,
                   max_steps=args.max_steps, alpha=args.length_penalty)
    for k in cutoffs:
        summary[f'top_{k}'] = sum(top_k[:k]) / n
    if args.beam_size >= 10:
        summary['mrr_10'] = reciprocal / n
    with open(os.path.join(out_dir, args.split + '_summary.csv'), 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)
    print(args.split.upper(), 'SUMMARY', summary)
    print("Results:", out_dir)


if __name__ == '__main__':
    main()
