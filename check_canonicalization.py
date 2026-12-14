"""Recompute mappings without overwriting the frozen Graph2Edits input."""
import csv
from pathlib import Path

from rdkit import Chem, rdBase
from canonicalize_prod import remap_rxn_smi


def key(rxn):
    result = []
    for side in rxn.split(">>"):
        mol = Chem.MolFromSmiles(side)
        if mol is None:
            raise ValueError("Invalid molecule")
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        result.append(Chem.MolToSmiles(mol, isomericSmiles=True))
    return result


def main():
    root = Path(__file__).resolve().parent / "data/uspto_50k"
    print("RDKit", rdBase.rdkitVersion)
    errors = 0
    for split in ("train", "valid", "test"):
        def rows(prefix):
            with (root / f"{prefix}_{split}.csv").open(newline="") as f:
                yield from csv.DictReader(f)
        n = changed = mismatch = 0
        field = "reactants>reagents>production"
        for n, (raw, ref) in enumerate(zip(rows("raw"), rows("canonicalized"), strict=True), 1):
            if any(raw[k] != ref[k] for k in ("id", "class")):
                raise ValueError(f"{split}: different ID or class at record {n}")
            new = remap_rxn_smi(raw[field])[0]
            if new != ref[field]:
                changed += 1
                if key(new) != key(ref[field]):
                    mismatch += 1
                    print(f"{split}: unmapped mismatch, record {n}")
        print(f"{split}: {n} records, {changed} string differences, {mismatch} unmapped differences")
        errors += mismatch
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
