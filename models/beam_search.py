import math
import numpy as np
from typing import List
import torch
import torch.nn.functional as F
from rdkit import Chem

from utils.rxn_graphs import MolGraph
from utils.collate_fn import get_batch_graphs
from prepare_data import apply_edit_to_mol
from utils.reaction_actions import (AddGroupAction, AtomEditAction,
                                    BondEditAction, Termination)


class BeamSearch:
    def __init__(self, model, step_beam_size, beam_size, use_rxn_class,
                 length_penalty: float = 0.1):
        self.model = model
        self.step_beam_size = step_beam_size
        self.beam_size = beam_size
        self.use_rxn_class = use_rxn_class
        self.length_penalty = length_penalty

    def process_path(self, path, rxn_class):
        new_paths = []

        prod_mol = path['prod_mol']
        steps = path['steps'] + 1
        prod_tensors = self.model.to_device(path['tensors'])

        edit_logits, state, state_scope = self.model.compute_edit_scores(
            prod_tensors, path['scopes'], path['state'], path['state_scope'])

        edit_logits = edit_logits[0]
        edit_logits = F.log_softmax(edit_logits, dim=-1)
        k = min(self.step_beam_size, edit_logits.numel())
        top_k_vals, top_k_idxs = torch.topk(edit_logits, k=k)

        for beam_idx, (topk_idx, val) in enumerate(zip(top_k_idxs, top_k_vals)):
            edit, edit_atom = self.get_edit_from_logits(
                mol=prod_mol, idx=topk_idx)
            log_prob = path['log_prob'] + val.item()
            val = math.exp(val.item())
            new_prob = math.exp(log_prob)

            if edit == 'Terminate':
                edits_prob, edits = [], []
                edits_prob.extend(path['edits_prob'])
                edits_prob.append(val)
                edits.extend(path['edits'])
                edits.append(edit)
                final_path = {
                    'prod_mol': prod_mol,
                    'steps': steps,
                    'prob': new_prob, 'log_prob': log_prob,
                    'edits_prob': edits_prob,
                    'tensors': path['tensors'],
                    'scopes': path['scopes'],
                    'state': state,
                    'state_scope': state_scope,
                    'edits': edits,
                    'edits_atom': path['edits_atom'],
                    'finished': True,
                }
                new_paths.append(final_path)

            else:
                try:
                    int_mol = apply_edit_to_mol(mol=Chem.Mol(
                        prod_mol), edit=edit, edit_atom=edit_atom)
                    prod_graph = MolGraph(mol=Chem.Mol(
                        int_mol), rxn_class=rxn_class, use_rxn_class=self.use_rxn_class)
                    prod_tensors, prod_scopes = get_batch_graphs(
                        [prod_graph], use_rxn_class=self.use_rxn_class)
                    edits_prob, edits, edits_atom = [], [], []
                    edits_prob.extend(path['edits_prob'])
                    edits_prob.append(val)
                    edits.extend(path['edits'])
                    edits.append(edit)
                    edits_atom.extend(path['edits_atom'])
                    edits_atom.append(edit_atom)
                    new_path = {
                        'prod_mol': int_mol,
                        'steps': steps,
                        'prob': new_prob, 'log_prob': log_prob,
                        'edits_prob': edits_prob,
                        'tensors': prod_tensors,
                        'scopes': prod_scopes,
                        'state': state,
                        'state_scope': state_scope,
                        'edits': edits,
                        'edits_atom': edits_atom,
                        'finished': False,
                    }
                    new_paths.append(new_path)
                except (ValueError, RuntimeError, IndexError, TypeError, AttributeError, KeyError):
                    continue

        return new_paths

    def _score_path(self, path):
        return path['log_prob'] / max(1, path['steps']) ** self.length_penalty

    def get_top_k_paths(self, paths):
        k = min(len(paths), self.beam_size)
        path_argsort = np.argsort([-self._score_path(path) for path in paths])
        filtered_paths = [paths[i] for i in path_argsort[:k]]
        return filtered_paths

    def get_edit_from_logits(self, mol, idx):
        idx = int(idx.item())

        num_bonds = mol.GetNumBonds()
        num_atoms = mol.GetNumAtoms()
        bond_outdim = self.model.bond_outdim
        atom_outdim = self.model.atom_outdim

        max_bond_idx = num_bonds * bond_outdim
        max_atom_idx = max_bond_idx + num_atoms * atom_outdim

        if idx == max_atom_idx:
            return 'Terminate', []

        if idx < max_bond_idx:
            bond_idx = idx // bond_outdim
            edit_idx = idx % bond_outdim
            bond = mol.GetBondWithIdx(bond_idx)
            a1 = bond.GetBeginAtom().GetAtomMapNum()
            a2 = bond.GetEndAtom().GetAtomMapNum()
            a1, a2 = sorted([a1, a2])
            edit_atom = [a1, a2]
            edit = self.model.bond_vocab.get_elem(edit_idx)
            return edit, edit_atom

        local_idx = idx - max_bond_idx
        atom_idx = local_idx // atom_outdim
        edit_idx = local_idx % atom_outdim
        a1 = mol.GetAtomWithIdx(atom_idx).GetAtomMapNum()
        edit_atom = a1
        edit = self.model.atom_vocab.get_elem(edit_idx)
        return edit, edit_atom

    def _dedup_finished_paths(self, paths):
        best = {}
        for path in paths:
            if not path.get('final_smi'):
                continue
            smi = frozenset(path['final_smi'].split('.'))
            score = self._score_path(path)
            if smi not in best or score > self._score_path(best[smi]):
                best[smi] = path
        dedup_paths = list(best.values())
        dedup_paths = sorted(dedup_paths, key=lambda x: self._score_path(x),
                             reverse=True)
        return dedup_paths[:self.beam_size]

    def run_search(self, prod_smi: str, max_steps: int = 9,
                   rxn_class: int = None) -> List[dict]:
        product = Chem.MolFromSmiles(prod_smi)
        Chem.Kekulize(product)
        prod_graph = MolGraph(mol=Chem.Mol(
            product), rxn_class=rxn_class, use_rxn_class=self.use_rxn_class)
        prod_tensors, prod_scopes = get_batch_graphs(
            [prod_graph], use_rxn_class=self.use_rxn_class)

        start_path = {
            'prod_mol': product,
            'steps': 0,
            'prob': 1.0, 'log_prob': 0.,
            'edits_prob': [],
            'tensors': prod_tensors,
            'scopes': prod_scopes,
            'state': None,
            'state_scope': None,
            'edits': [],
            'edits_atom': [],
            'finished': False,
        }

        paths = [start_path]

        for step_i in range(max_steps):
            followed_path = [path for path in paths if not path['finished']]
            if len(followed_path) == 0:
                break

            paths = [path for path in paths if path['finished']]

            for path in followed_path:
                new_paths = self.process_path(path, rxn_class)
                paths += new_paths

            paths = self.get_top_k_paths(paths)

            if all(path['finished'] for path in paths):
                break

        finished_paths = []
        for path in paths:
            if path['finished']:
                try:
                    int_mol = product
                    path['rxn_actions'] = []
                    for i, edit in enumerate(path['edits']):
                        if int_mol is None:
                            break
                        if edit == 'Terminate':
                            edit_exe = Termination(action_vocab='Terminate')
                            path['rxn_actions'].append(edit_exe)
                            pred_mol = edit_exe.apply(int_mol)
                            [a.ClearProp('molAtomMapNumber')
                             for a in pred_mol.GetAtoms()]
                            pred_mol = Chem.MolFromSmiles(
                                Chem.MolToSmiles(pred_mol))
                            final_smi = Chem.MolToSmiles(pred_mol)
                            path['final_smi'] = final_smi

                        elif edit[0] == 'Change Atom':
                            edit_exe = AtomEditAction(
                                path['edits_atom'][i], *edit[1],
                                action_vocab='Change Atom')
                            path['rxn_actions'].append(edit_exe)
                            int_mol = edit_exe.apply(int_mol)

                        elif edit[0] == 'Delete Bond':
                            edit_exe = BondEditAction(
                                *path['edits_atom'][i], *edit[1],
                                action_vocab='Delete Bond')
                            path['rxn_actions'].append(edit_exe)
                            int_mol = edit_exe.apply(int_mol)

                        if edit[0] == 'Change Bond':
                            edit_exe = BondEditAction(
                                *path['edits_atom'][i], *edit[1],
                                action_vocab='Change Bond')
                            path['rxn_actions'].append(edit_exe)
                            int_mol = edit_exe.apply(int_mol)

                        if edit[0] == 'Attaching LG':
                            edit_exe = AddGroupAction(
                                path['edits_atom'][i], edit[1],
                                action_vocab='Attaching LG')
                            path['rxn_actions'].append(edit_exe)
                            int_mol = edit_exe.apply(int_mol)

                    finished_paths.append(path)

                except (ValueError, RuntimeError, TypeError, AttributeError):
                    # Failed reconstructions are not candidate reactant sets.
                    continue
        return self._dedup_finished_paths(finished_paths)
