Official implementation of the AAAI 2027 paper:

**Bridging Generation and Ranking in Graph-Edit Retrosynthesis**

[Paper (arXiv)](https://arxiv.org/abs/2612.21760) |
[Pretrained Checkpoint](https://huggingface.co/jlu-jsy/FoRD)

# FoRD: Bridging Generation and Ranking in Graph-Edit Retrosynthesis

AAAI-27 · Shuyang Jiao, Xiaoyu Xing, Chengcheng Xu, Wenzhuo Song, Xueyan Liu

This repository implements FoRD. It covers supervised training, Focused R-Drop, length-normalized beam search and canonical reactant-set evaluation. Pretrained Graph2Edits-based FoRD checkpoints are available on [Hugging Face](https://huggingface.co/jlu-jsy/FoRD). This repository does not include MEGAN, R-SMILES or external rerankers. The default objective follows the paper equations.

## Framework

![FoRD Framework](assets/ford_framework.png)

## Environment and inputs

Run from this directory on Linux. The environment targets CUDA 11.8.
For CPU-only testing replace the torch entry with torch==2.6.0+cpu and
the wheel index suffix cu118 with cpu.

```bash
conda env create -f ford_env.yml
conda activate ford
python -m unittest -v test_ford
```

## Reproduce the data pipeline

Use the fixed [Graph2Edits split](https://github.com/Jamson-Zhong/Graph2Edits/tree/b12e97391c378e46e79e617d80017e95b21bba65/data/uspto_50k).
The default download retrieves only three canonicalized files and verifies their
SHA-256 digests. Offline users can copy canonicalized_{train,valid,test}.csv
into data/uspto_50k/ and run the verification command. Existing files are
never overwritten by the downloader. Use a clean workspace for preprocessing:
do not write through a symlink to another experiment's data.

```bash
python get_data.py
python get_data.py --verify
```

Optional: inspect the raw-to-canonical transformation without replacing inputs.

```bash
python get_data.py --raw
python check_canonicalization.py
```

The check calls the original Graph2Edits canonicalize_prod.py mapping function.
Running that upstream file directly writes canonicalized CSVs, so use a separate
scratch copy for that. Source files contain id, class and reactants>reagents>production.

The next commands derive the vocabulary from training only and extract edits
for all splits. Only training requires tensor batches. Use trusted joblib files
and checkpoints. In a fresh workspace, run:

```bash
python preprocess.py --mode train
python preprocess.py --mode valid
python preprocess.py --mode test
python prepare_data.py --mode train --batch_size 32
CUDA_VISIBLE_DEVICES=0 bash run_ford.sh unknown
```

The wrapper trains for 200 epochs (example seed 42) then evaluates best.pt once
on test at the fixed paper alpha. For known classes, prepare the other batches
with `python prepare_data.py --mode train --use_rxn_class` and run
`CUDA_VISIBLE_DEVICES=0 bash run_ford.sh known`. For manual training only,
run `python train.py --epochs 200 --seed 42`. Add --use_rxn_class to manual
training and evaluation for the known setting. Training saves best.pt and improving/tied epoch checkpoints
under experiments/uspto_50k/{without_rxn_class,with_rxn_class}/RUN.
The scheduler and checkpoint use greedy validation edit-sequence accuracy.
Beam validation uses canonical reactant-set accuracy, a separate metric.

## Pretrained Checkpoint

The pretrained FoRD checkpoint on USPTO-50K (unknown reaction
classes) is publicly available on
[Hugging Face](https://huggingface.co/jlu-jsy/FoRD).

| Backbone | Reaction Class | Top-1 (%) | Top-3 (%) | Top-5 (%) | Top-10 (%) | Checkpoint |
|---|---|---:|---:|---:|---:|---|
| Graph2Edits + FoRD | Unknown | 58.0 | 79.9 | 86.9 | 92.2 | [Download](https://huggingface.co/jlu-jsy/FoRD/resolve/main/FoRD_Graph2Edits_USPTO50K_Unknown.pt) |

### Download the checkpoint

```bash
RUN=pretrained_ford
CKPT_DIR=experiments/uspto_50k/without_rxn_class/$RUN

mkdir -p "$CKPT_DIR"

wget -O "$CKPT_DIR/epoch_116.pt" \
    https://huggingface.co/jlu-jsy/FoRD/resolve/main/FoRD_Graph2Edits_USPTO50K_Unknown.pt
```

### Reproduce the reported results

After completing the data preprocessing described above,
run the following command without retraining:

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
    --dataset uspto_50k \
    --split test \
    --experiments pretrained_ford \
    --checkpoint epoch_116.pt \
    --beam_size 10 \
    --step_beam_size 10 \
    --max_steps 9 \
    --length_penalty 0.1
```

Expected results on the complete USPTO-50K test set
(5,004 reactions):

| Metric | Accuracy (%) |
|---|---:|
| Top-1 | 57.9536 |
| Top-3 | 79.9161 |
| Top-5 | 86.8505 |
| Top-10 | 92.1663 |

The checkpoint and decoding configuration reproduce the
reported FoRD results in the AAAI-27 paper after rounding
to one decimal place.

## Manual evaluation (skip if using the wrapper)

Replace RUN with the printed run directory's timestamp only.
To evaluate an older checkpoint pass --checkpoint epoch_N.pt.

```bash
RUN=replace_with_timestamp
python eval.py --experiments "$RUN" --split valid --length_penalty 0.1
# Once checkpoint and alpha are fixed:
python eval.py --experiments "$RUN" --split test --length_penalty 0.1
```

To reselect alpha, compare 0.1, 0.2, ..., 1.0 on **valid** only before testing.
The default beam width and per-path expansion cap are 10; max_steps is 9
including termination. For the larger search use --beam_size 50 --step_beam_size 50.
The split-specific output under eval/ contains ranked predictions and a CSV
with exact-match fractions, not percentages, and MRR@10 for beams of at least 10.
Reported path probability is unnormalized by length; ranking uses log probability / T^alpha.

## Configurations

| Setting | Additional training flags | Decoding alpha |
|---|---|---|
| CE baseline | --rdrop_alpha 0 --label_smoothing 0 | 0 |
| Label smoothing | --rdrop_alpha 0 | 0 |
| Label smoothing + normalized decoding | reuse previous checkpoint | validation-selected |
| R-Drop control (first-view CE + symmetric KL) | --rdrop_mode standard --label_smoothing 0 | 0 |
| FoRD | none | 0.1 |
| Replace focused KL only | --rdrop_mode full | 0.1 |

For individual ablations, set one of --focused_gold_weight, --focused_margin_weight,
--focused_path_weight or --focused_first_step_boost to 0. The full-KL variant
keeps temperature scaling, key-step weighting and the other three terms.

## Attribution

The backbone and preprocessing are based on Graph2Edits (Zhong et al.,
*Retrosynthesis prediction using an end-to-end graph generative architecture
for molecular graph editing*, 2023). Please credit Graph2Edits, R-Drop and FoRD
when using this implementation. No new license is assigned to upstream code.

Upstream code attribution and MIT terms: [LICENSE-Graph2Edits](LICENSE-Graph2Edits).

## Citation

If you find our work useful, please cite:

```bibtex
@inproceedings{jiao2027ford,
  title={Bridging Generation and Ranking in Graph-Edit Retrosynthesis},
  author={Jiao, Shuyang and Xing, Xiaoyu and Xu, Chengcheng and
          Song, Wenzhuo and Liu, Xueyan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
