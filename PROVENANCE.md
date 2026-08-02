# Provenance

A record of what went into this project and under what terms, so that anyone using the code or the released weights can see the inputs without reconstructing them.

Licenses below are as published by each upstream on the date shown. This is a record of inputs, not legal advice, and nothing here should be read as an interpretation of anyone's terms.

## Own work

**The code and the weights are licensed differently.**

Code in this repository is licensed **Apache-2.0** ([`LICENSE`](LICENSE)).

The released weights are **research-use only** ([`LICENSE.weights`](LICENSE.weights)): no redistribution without permission, no commercial use without a licensing agreement. Those terms mirror MIST-28M's, because the weights were trained to predict MIST's embeddings and MIST's card does not say whether its research-only condition is meant to reach a model trained on its outputs. Rather than assert a reading that might grant more than is ours to grant, the release grants no more than MIST does. See the MIST section below.

The weights are also a **fine-tune of DINOv2**, so they are a derivative of it. Apache-2.0 section 4 permits a derivative work to carry different terms provided the original's conditions are still met, so DINOv2's attribution and the Apache-2.0 text travel with every distribution: see [`NOTICE`](NOTICE).

## Code and models

| Input | License | Verified | Role |
|---|---|---|---|
| [MIST-28M](https://huggingface.co/mist-models/mist-28M-ti624ev1) | `apache-2.0` tag, with a narrower Use and Restrictions section, see below | 2026-08-02, HF model card | Frozen alignment target. Not modified, not redistributed |
| DINOv2 (`vit_small_patch14_reg4_dinov2.lvd142m`) | Apache-2.0 | from upstream repo | Vision backbone. Fine-tuned; the released weights derive from it |
| [RanDepict](https://pypi.org/project/randepict/) 1.3.0 | MIT | 2026-07-18, PyPI | Depiction generation |
| [smirk](https://pypi.org/project/smirk/) 0.2.0 | Apache-2.0 | 2026-07-18, PyPI | MIST's tokenizer |
| [epam-indigo](https://pypi.org/project/epam-indigo/) 1.11.0 | Apache-2.0 | 2026-07-18, PyPI | RanDepict rendering backend, version-pinned for functional reasons (see [`generation/README.md`](generation/README.md)) |
| CDK 2.8 (via JPype) | LGPL-2.1-or-later | from upstream | RanDepict rendering backend, used unmodified. Not resolved by `uv`: it ships as `cdk-2.8.jar` bundled inside the RanDepict wheel, which is why the version is recorded here by hand |
| RDKit | BSD-3-Clause | from upstream | Chemical identity, canonicalization, fingerprints |
| PyTorch / torchvision | BSD-3-Clause | from upstream | Training and inference |
| timm | Apache-2.0 | from upstream | Backbone loading |
| transformers | Apache-2.0 | from upstream | Text tower loading |
| tqdm | MPL-2.0 AND MIT | installed metadata | Progress reporting |
| certifi (via requests) | MPL-2.0 | installed metadata | CA bundle for dataset downloads |

Dependencies are fetched from PyPI by `uv sync`; nothing is vendored in this repository. CDK is the exception worth naming: it is not on PyPI and arrives inside the RanDepict wheel rather than as a resolved dependency, so `uv.lock` does not pin it.

DINOv3 is **not used** here, and nothing in this repository depends on it.

## Data

| Dataset | Terms | Use |
|---|---|---|
| **PubChem** (`CID-SMILES` bulk export) | See [NCBI's data usage policies](https://www.ncbi.nlm.nih.gov/home/about/policies/) | **Training. The sole molecule source.** Only the PubChem-computed canonical SMILES column is consumed |
| **WildMol-10k**, from [MolParser-7M](https://huggingface.co/datasets/UniParser/MolParser-7M) (repo config `test_simple_10k`) | CC-BY-NC-SA-4.0, non-commercial | **Evaluation only** |
| MoleculeNet (BBBP, ESOL, BACE, Lipophilicity, Tox21) | Per dataset, see below | Linear probe, scaffold-split. **Not redistributed** |

Per-dataset snapshot versions and checksums are in [`data/MANIFEST.yaml`](data/MANIFEST.yaml).

### Training molecules come from PubChem only

Every molecule used for training is drawn from the PubChem bulk SMILES export. No other molecule source is used, and no other molecule database is present in the training pipeline.

### WildMol-10k is evaluation only

This is the rule the pipeline is built around, and it is enforced rather than intended:

- It is **never trained on.** Training sets are deduplicated against every evaluation set by InChIKey before any run, and the dedup report carries a positive control.
- It is **never redistributed**, in any form, including derived artifacts such as its cached MIST embeddings and DINOv2 features.
- Nothing derived from it is included in the released weights.

### The MoleculeNet probe sets are not redistributed

DeepChem hosts these CSVs and DeepChem's own code is MIT, but the datasets are third-party curations with their own upstream provenance, described in the MoleculeNet paper (§3.1):

| Probe set | Where MoleculeNet says it comes from |
|---|---|
| Lipophilicity | *"curated from ChEMBL database"*, 4,200 compounds |
| BBBP | a single published permeability study |
| ESOL | Delaney's published solubility data |
| BACE | *"experimental values reported in scientific literature"* |
| Tox21 | the public Tox21 initiative / 2014 Data Challenge |

Rather than reason about five different sets of terms, none of which is a blanket grant, this repository ships none of that data:

- **The committed scaffold splits carry InChIKeys and Bemis-Murcko scaffolds only**, no source molecules and no measured labels. A scaffold is a ring-system substructure this project derived, not a row of the upstream dataset; the partition is this project's own work, and the measurements are not.
- **Labels are joined at load time** from the copy the user downloads to `data/external/`. `load_probe_split` reads the key list and `load_probe_source` supplies the rest, raising rather than silently proceeding if the two disagree.
- `data/MANIFEST.yaml` carries the URL, snapshot date and checksum for each source file, so what a run consumed is still pinned exactly.

This is the same reasoning that kept ChEMBL out of the training pipeline. ChEMBL is share-alike, and Lipophilicity is ChEMBL-derived, so redistributing those labels would have been in tension with a decision already taken elsewhere in this project.

### MIST-28M

The released weights emit vectors in MIST-28M's embedding space. MIST is used frozen: it is not fine-tuned, not modified, and not redistributed here.

Its authors state that it was pretrained on Enamine REAL Space. Enamine is not a molecule source for this project.

**Its model card carries two different sets of terms, and the narrower one is easy to miss.** The frontmatter declares `license: apache-2.0`, while a *Use and Restrictions* section in the body reads:

> Model weights are provided as-is for research purposes only, without guarantees of correctness, fitness for purpose, or warranties of any kind.
>
> - No redistribution without permission
> - No commercial use without licensing agreement

Recorded here because it can reach past this repository, though less far than it first appears. MIST is used frozen and is not redistributed, so nothing in this project turns on it.

The released weights emit into MIST's embedding space, but that does not make them dependent on MIST. They map pixels to a 512-d vector on their own, and image-to-image similarity, clustering, and use as features for a downstream model all run without MIST ever being loaded: `41_probe.py --source aligned` is exactly that path, and it never instantiates the text tower. What needs MIST is the cross-modal comparison, embedding *molecules* to compare images against, which is the headline retrieval evaluation.

So MIST's terms apply to whoever runs MIST, and anyone doing that should read the card rather than infer terms from the Apache-2.0 tag or from this project's own Apache-2.0 licence, which covers this repository's code and cannot grant anything about MIST. The card lists a contact for licensing inquiries.

## What travels with the released weights

- [`LICENSE.weights`](LICENSE.weights), the research-only terms the weights themselves are released under.
- The Apache-2.0 license text and the DINOv2 attribution in [`NOTICE`](NOTICE), because the weights are a derivative of DINOv2. Both travel even though the weights carry stricter terms, since that is the condition Apache-2.0 attaches to relicensing a derivative.
- A statement that the output space is MIST's, so the weights are not a standalone molecule encoder.
- The training-data description above.

## Depiction images

The generated depiction images are not published. They are roughly 60 GB and regenerable; `data/MANIFEST.yaml` and the generation config in [`generation/`](generation/) are what reproduce them.

## Upstream names

RDKit, PyTorch, timm, transformers, RanDepict, smirk, Indigo, CDK, DINOv2 and MIST are named here descriptively, to record what was used. None of those projects endorse this work.
