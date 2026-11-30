"""Package an independent Streamlit source tree for the public demo."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_FILES = (
    "main.py", "requirements.txt", "README.md", ".streamlit/config.toml",
    "amia/__init__.py", "amia/config.py", "amia/documents.py",
    "amia/education.py", "amia/groq_demo.py", "amia/statistics.py",
    "amia/agent.py", "amia/contracts.py", "amia/retrieval.py", "amia/web_search.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.output, "x", ZIP_DEFLATED) as archive:
        for name in PUBLIC_FILES:
            archive.write(ROOT / name, name)
        archive.writestr(
            ".streamlit/secrets.toml.example",
            'AMIA_PROFILE = "portfolio"\n',
        )
    print(args.output)


if __name__ == "__main__":
    main()
