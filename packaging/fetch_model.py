"""Cache the bundled embedding model: python packaging/fetch_model.py <dir>"""
import sys
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: fetch_model.py <dir>")
        return 2
    d = Path(sys.argv[1]).resolve()
    d.mkdir(parents=True, exist_ok=True)
    from fastembed import TextEmbedding

    vec = list(TextEmbedding(MODEL, cache_dir=str(d)).embed(["hello"]))[0]
    assert len(vec) == 384, len(vec)
    print(f"cached {MODEL} in {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
