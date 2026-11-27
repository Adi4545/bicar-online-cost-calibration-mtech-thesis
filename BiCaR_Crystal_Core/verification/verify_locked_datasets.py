"""Read-only check of supplied Omega Infinity dataset bytes against the existing lock."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--root", action="append", type=Path, required=True,
                        help="Checkout containing project-relative files. Can be repeated.")
    parser.add_argument("--v2-only", action="store_true")
    args = parser.parse_args()
    entries = json.loads(args.lock.read_text())["datasets"]
    if args.v2_only:
        v2 = {"xRouteBench-Generic", "LLMRouterBench-Untouched20"}
        entries = [item for item in entries if item["name"] in v2]
        if len(entries) != 2 or {item["name"] for item in entries} != v2:
            raise SystemExit("Both v2 dataset entries must be present in the supplied lock.")

    all_matched = True
    for item in entries:
        rel = Path(item["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise SystemExit(f"Expected a project-relative path in the lock: {rel}")
        found = {str(root / rel): sha256(root / rel) for root in args.root if (root / rel).is_file()}
        matched = item["sha256"] in found.values()
        all_matched &= matched
        state = "MATCH" if matched else "HASH MISMATCH" if found else "MISSING"
        print(f"{state:13} {item['name']}  {rel}")
        if not matched:
            print(f"{'':13} Expected {item['sha256']}")
            for path, digest in found.items():
                print(f"{'':13} Got      {digest}  {path}")
    if not all_matched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
