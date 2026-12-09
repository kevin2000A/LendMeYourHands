"""Prepare the eight-source mixture for a local directory or an object store."""
import argparse
import json
import os
from pathlib import Path


def write_mixture(target, mixture):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if json.loads(target.read_text()) != mixture:
            raise FileExistsError(f"{target} contains a different mixture. Choose a new output path.")
        print(f"reusing {target}")
        return
    with target.open("x") as stream:
        json.dump(mixture, stream, indent=2)
        stream.write("\n")
    print(f"wrote {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-root", type=Path, help="Local directory containing one prepared subdirectory per dataset entry")
    args = parser.parse_args()
    template = args.template.read_text()
    mixture = json.loads(template)
    if args.data_root is not None:
        root = str(args.data_root.expanduser().resolve())
        paths = {"<EGO_REMOTE>": root, "<EGO_LOCAL>": root}
        for source in mixture["datasets"]:
            source.pop("conf_path", None)
    else:
        paths = {token: os.environ[var].rstrip("/") for token, var in (
            ("<EGO_REMOTE>", "WAM_EGO_REMOTE"), ("<EGO_LOCAL>", "WAM_EGO_LOCAL"),
            ("<PETREL_CONF>", "WAM_PETREL_CONF"), ("<PETREL_CONF_EGOSTANDARD>", "WAM_PETREL_CONF_EGOSTANDARD"),
        ) if token in template}

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(child) for key, child in value.items()}
        if isinstance(value, list):
            return [resolve(child) for child in value]
        if isinstance(value, str):
            for token, path in paths.items():
                if value.startswith(token):
                    return path.rstrip("/") + value[len(token):] if value != token else path
        return value

    write_mixture(args.output, resolve(mixture))


if __name__ == "__main__":
    main()
