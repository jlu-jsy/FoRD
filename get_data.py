"""Fetch or verify the exact Graph2Edits USPTO-50K split used as FoRD input."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REV = "b12e97391c378e46e79e617d80017e95b21bba65"
ROOT = Path(__file__).resolve().parent
BASE = f"https://raw.githubusercontent.com/Jamson-Zhong/Graph2Edits/{REV}/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify local files offline")
    parser.add_argument("--raw", action="store_true", help="Also include raw CSVs")
    args = parser.parse_args()
    for line in (ROOT / "uspto50k.sha256").read_text().splitlines():
        digest, name = line.split()
        path = ROOT / name
        if not args.raw and path.name.startswith("raw_"):
            continue
        if path.is_file():
            payload = path.read_bytes()
        elif args.verify:
            raise FileNotFoundError(path)
        else:
            with urlopen(BASE + name, timeout=120) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA256 for {name}; refusing to overwrite.")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(payload)
        print("Verified", name)


if __name__ == "__main__":
    main()
