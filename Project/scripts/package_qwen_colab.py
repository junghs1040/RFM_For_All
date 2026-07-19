"""Create the small source archive uploaded by the Qwen Colab notebook."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


FILES = (
    "requirements-qwen-server.txt",
    "scripts/__init__.py",
    "scripts/serve_qwen_esa.py",
    "models/__init__.py",
    "models/qwen_esa_generator.py",
    "esa/__init__.py",
    "esa/generated_compiler.py",
    "esa/ontology.py",
    "esa/schema.py",
    "esa/validator.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the remote Qwen server for Colab")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dist/qwen_esa_colab.zip"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for relative in FILES:
            source = root / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            archive.write(source, Path("Project") / relative)
    print(output.resolve())


if __name__ == "__main__":
    main()
