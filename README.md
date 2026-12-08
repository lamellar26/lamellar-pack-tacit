# lamellar-pack-tacit

A domain-agnostic **Tacit Knowledge & Style-Transfer Plate** for [Lamellar](https://github.com/lamellar26/lamellar).

Distills structural patterns, tone, and editorial craft from any corpus into portable, multilingual N-language style packs with a deterministic **Anti-Copy N-Gram Gate** (preventing verbatim copying from source materials).

## Features
- **Zero-copy distillation (`tacitcore.distiller`)**: Extracts abstract structural craft rules rather than raw quotes.
- **Deterministic Anti-Copy Gate (`tacitcore.anticopy`)**: SQLite-backed N-gram overlap verifier ensures generated outputs never plagiarize source corpora.
- **Portable N-Language Manifests**: Works across any target locale with clean `pack.py` Lamellar hooks.

## Quickstart
```bash
pip install lamellar-pack-tacit
```

## License
Apache-2.0
