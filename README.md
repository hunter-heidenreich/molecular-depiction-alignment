# molecular-depiction-alignment

Aligning images of molecular structure diagrams into the embedding space of a frozen chemistry language model, two ways, and measuring which one survives contact with real literature depictions.

A depiction that embeds where its *molecule* embeds is a drop-in molecular representation: anything downstream that consumed a structure embedding can consume an image instead. The question here is not whether that can be made to work, but which alignment objective does it better, and whether the answer is a property of the objective or of the setup it was measured in.

## The experiment

One frozen text tower ([MIST-28M](https://huggingface.co/mist-models/mist-28M-ti624ev1)), one vision tower ([DINOv2](https://arxiv.org/abs/2304.07193) ViT-S/14-reg), and a single 197,120-parameter linear map between them. Two objectives, and **nothing else differs**: same molecules, same scaffold splits, same seed, same evaluation, checked by an assertion before any table prints.

- **Arm A, contrastive.** The [SigLIP](https://arxiv.org/abs/2303.15343) sigmoid pairwise loss, which unlike [CLIP](https://arxiv.org/abs/2103.00020)'s softmax treats every pair in the batch as an independent binary problem and so does not need a large batch to see enough negatives.
- **Arm B, predictive.** Regress the frozen target directly in latent space, with no negatives. This is the **joint-embedding predictive architecture** (JEPA) move, introduced for vision by [I-JEPA](https://arxiv.org/abs/2301.08243): predict a *representation* rather than discriminate against negatives or reconstruct pixels. Here it operates as an alignment head rather than as encoder pretraining.

The comparison is the deliverable. The models are how it was obtained.

## Results

Retrieval R@1 against 64-molecule galleries of nearest-Tanimoto distractors. **OOD is WildMol-10k**, real depictions extracted from patents and papers, held out and never trained on.

| | frozen backbone | | trainable backbone | |
|---|---|---|---|---|
| | contrastive | predictive | contrastive | predictive |
| in-distribution | 0.0617 | 0.0310 | **0.5938** | 0.4963 |
| **out-of-distribution** | 0.0410 | 0.0310 | **0.4555** | 0.2847 |
| degradation to real | -34% | 0% | **-23%** | -43% |

Three findings, in order of how much they cost to establish:

**With the backbone frozen, the ceiling is the representation.** Not the data and not the objective. Fifty times more data moved a closed-form ridge ceiling by +0.020 against +0.088 predicted by a log-linear law fitted at small scale; 54.3% of DINOv2's feature variance on these images is depiction *style* rather than molecular identity. A linear head can reorganize what the backbone encodes and cannot manufacture what it discarded.

**Unfreezing moves retrieval 9 to 16x, and it transfers.** Both arms, both splits. That last clause is the part that matters: an earlier lever (running the backbone at its native 518px) improved every synthetic-image metric by multiple standard deviations and moved the real-depiction metric by less than one. It was fitting the renderer's ink, not learning chemistry. Unfreezing does not behave that way, and three probe tasks that were flat under the frozen backbone become non-flat.

**The pre-registered prediction was right, and its stated mechanism was wrong.** Before any number existed, the predictive arm was predicted to transfer better out of distribution, on the reasoning that regressing a fixed target cannot exploit in-batch shortcuts the way a contrastive objective can. Frozen, that held. Unfrozen, it **inverts**: contrastive degrades 23% to real depictions against predictive's 43% and wins outright. The ordering was a property of the frozen bottleneck, not of the objectives. Running only the first regime would have produced a confirmed prediction attached to a false explanation.

All three registered predictions are quoted verbatim in [`RESULTS.md`](RESULTS.md#pre-registration), together with how each came out. One of them was simply wrong.

Full numbers, the probe table, the harness gates, and the limitations are in **[`RESULTS.md`](RESULTS.md)**.

## Weights

Two models, identical except for the alignment objective. They are not interchangeable; the difference between them is the experiment.

| model | objective | stronger at |
|---|---|---|
| [`dinov2-mist-molecular-depiction-contrastive`](https://huggingface.co/hheiden/dinov2-mist-molecular-depiction-contrastive) | SigLIP sigmoid pairwise | retrieval, in-distribution and on real depictions |
| [`dinov2-mist-molecular-depiction-predictive`](https://huggingface.co/hheiden/dinov2-mist-molecular-depiction-predictive) | smooth-L1 regression onto the frozen target | agreement with MIST's own geometry |

```python
import timm, torch

backbone = timm.create_model(
    "vit_small_patch14_reg4_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224
)
backbone.load_state_dict(torch.load("backbone.pt", weights_only=True))
head = torch.nn.Linear(384, 512)
head.load_state_dict(torch.load("projection_head.pt", weights_only=True))
backbone.eval(); head.eval()

with torch.no_grad():
    embedding = head(backbone(pixels))   # (batch, 512), in MIST space
```

**Neither is a standalone molecule encoder.** The output space is MIST's, so anything comparative (retrieval, nearest-neighbour search) needs MIST to embed the molecules being compared against. Pool MIST with `last_hidden_state[:, 0, :]`; mean-pooling changes what the space means.

**The weights are research-use only** ([`LICENSE.weights`](LICENSE.weights)), which is stricter than the Apache-2.0 covering this repository's code. They were trained to predict MIST's embeddings, MIST is published research-only, and its card does not say whether that reaches a model trained on its outputs. Mirroring MIST's terms grants no more than MIST does rather than guessing. It may well be stricter than necessary, since the weights contain no MIST parameters and run without it; that is the direction chosen deliberately. Reasoning in [`PROVENANCE.md`](PROVENANCE.md).

## Scope

I liked the MIST paper, wanted contrastive and predictive alignment in my hands rather than in my head, and spent a couple of weekends finding out how they compare on a domain that has a real evaluation surface. That is the whole motivation. There is no roadmap and no commitment to continue.

**This is not an OCSR contribution.** Optical chemical structure recognition, reading a molecule out of a picture, is a mature field: MolScribe, MolGrapher, DECIMER and Img2Mol all do it well, and the recent crop of chemistry vision-language models has taken the topology-aware image encoder idea as well. That was checked before building rather than discovered afterwards. What is here is a controlled experiment about alignment objectives, run on a domain that happens to have a real evaluation surface.

**And there is a structural catch worth stating early.** The training depictions are rendered *from* SMILES strings. A picture drawn from a string carries no information the string did not already have, so the in-distribution task is closer to inverting a renderer than to reading chemistry. The transfer to depictions that came from the world is the only part that tests something, which is why the OOD column above is the result and the in-distribution column is context.

## Two methodological choices that carry the result

**Raw cosine against MIST is not a measure of alignment.** Its embeddings occupy a narrow cone: two *unrelated* molecules sit at cosine 0.517, and a model that ignores its input entirely and emits the training centroid scores 0.720. Every cosine here is centered, **each side by its own training-split mean**, where chance is zero. The "own mean" part is load-bearing rather than fussy: centering both sides by the *target's* mean is valid only while the prediction lives at the target's scale, which the regression loss enforces and the normalized contrastive loss does not. Under the target-centered version an oracle predictor emitting unit-norm vectors scores **-0.0103**, where the correct metric gives **+0.9999**.

**Checkpoints are selected on the one metric neutral between the two arms.** Their losses are on different scales, so selecting each on its own loss would turn the comparison into a comparison of two selection procedures. Centered cosine is neutral by construction, and it still failed: it selected **epoch 1 of 24** for the contrastive arm, in both trainable modes, costing a factor of 2.6 on in-distribution R@1. The rule was not changed afterwards, because changing a criterion once you have seen which checkpoint it picked is exactly the retrofitting that pre-registration exists to prevent. Both epochs are reported instead, and the released contrastive weights are the final epoch, stated as such on the model card.

## Correctness contract

Requirements, not preferences. Violating any of them produces numbers that look fine and are wrong. The code refers to them by number.

1. **Everything is keyed by canonical SMILES / InChIKey.** The string that renders an image and the string fed to MIST must resolve to the same molecular identity. RanDepict may kekulize or transform internally, so this is enforced and tested, never assumed.
   - Kekulized SMILES is a *derived encoding*, never a key; it is recomputed at use time. Adding `clearAromaticFlags=True` looks tidier and silently displaces 6.7% of drug-like PubChem molecules. The displacement is molecule-dependent, which is harder to notice than a systematic offset would be.
   - RanDepict's returned cxSMILES is never re-derived into an identity. It drops stereochemistry in ~80% of depictions of a stereocentre molecule, so it is stored for its coordinates and keyed on the input.
2. **Never train on MolParser data.** Non-commercial, evaluation-only, never redistributed, including derived feature caches. See [`PROVENANCE.md`](PROVENANCE.md).
3. **MIST stays frozen**, pooled with `last_hidden_state[:, 0, :]`, never mean-pooled: that is upstream's own recipe for its similarity and property heads. Load with `add_pooling_layer=False`, or `AutoModel` attaches a randomly initialized pooler whose `pooler_output` returns plausible noise.
4. **Dedup against every evaluation set by InChIKey before any training run.** Overlap silently inflates retrieval and the OOD slice. The dedup report is a build artifact carrying a positive control, not a log line.
5. **Retrieval distractors are hard**, never random. Random distractors score near ceiling and measure nothing.
6. **Report in-distribution and OOD results together.** In-distribution is near-ceiling and presenting it alone misrepresents the result.
7. **The arms differ only in the objective.** Any other difference is a bug; `assert_comparable` checks it before a table is printed.

## Data

**Training on plain RDKit renders would be a mistake**, and avoiding it is the most consequential data decision here. One toolkit has one house style, a model trained only on it learns that style rather than chemistry, and the resulting brittleness is invisible to in-distribution metrics. So [RanDepict](https://github.com/OBrink/RanDepict) is the training engine from the start rather than an augmentation bolted on: it renders one SMILES through RDKit, Indigo, CDK and PIKAChU with style, hand-drawn and noise augmentation. That breadth *is* the training signal.

**Molecules come from PubChem and only PubChem.** One public source for the whole training set, recorded in [`PROVENANCE.md`](PROVENANCE.md).

**Out-of-distribution evaluation** uses [MolParser](https://arxiv.org/abs/2411.11098)'s WildMol-10k: 10,000 real patent and paper depictions. Because training is already RanDepict-diverse, this measures the genuine synthetic-to-real gap rather than a single-toolkit overfitting artifact.

> **MolParser data is evaluation only.** It is never trained on and never redistributed, in any form, including derived feature caches. Training sets are deduplicated against every evaluation set by InChIKey before any run, so this is enforced rather than intended.

## Getting started

| | |
|---|---|
| Python | 3.11+ (3.12 is the pinned dev interpreter) |
| Package manager | [uv](https://docs.astral.sh/uv/) |
| GPU | Optional. Apple Silicon MPS carries the small-scale development loop; full runs target a rented A10/A100-class card |
| JVM | **Only** for generating depictions. RanDepict reaches CDK through JPype |

```bash
uv sync                    # base: towers, training, eval
uv sync --dev              # adds pytest, ruff, basedpyright, pre-commit
uv run pre-commit install  # once per clone; hooks do not fire otherwise
uv run pytest -m "not network"   # drop the filter to also exercise the real checkpoints, which downloads them

cd generation && uv sync   # depiction generation only; needs a JVM on PATH
```

Depiction generation is a nested standalone project with its own lock, and not by preference: RanDepict needs NumPy 1.x and the training stack needs NumPy 2.x, so they *cannot* share an environment. Training, evaluation, linting and CI never touch it.

The drivers are numbered by pipeline stage. Three live in `generation/scripts/` because they need the JVM environment; the rest are in `scripts/`.

| stage | drivers |
|---|---|
| bring-up | `00_smoke_mist`, `01_bench_depict` *(generation)* |
| data | `10_sample_pubchem`, `11_dedup_eval_sets`, `12_split_probes`, `20_build_pair_set` *(generation)*, `21_merge_shards` *(generation)* |
| precompute | `20_precompute_mist`, `21_precompute_vision` |
| training | `30_train`, `31_compare`, `32_sweep_batch` |
| evaluation | `40_baselines`, `41_probe`, `50_extract_wildmol`, `51_retrieval_hard`, `52_retrieval_ood`, `53_rescore` |
| release | `54_export_weights` |

`31_compare.py` is the one that runs the comparison: it trains both arms on identical data and prints them side by side, refusing to print at all if `assert_comparable` finds any difference beyond the objective. The headline table above is the v2 tracks at 1M, so reproducing those exact numbers needs the 1M pair set; the command below runs the same comparison at the 20K development scale. `53_rescore.py` scores a checkpoint at any saved epoch, which is what quotes the contrastive arm at both its selected and its final epoch. `54_export_weights.py --verify` produces the published weights and checks the export is the same function of pixels as the checkpoint it came from.

```bash
uv run python scripts/31_compare.py \
    --tracks configs/tracks/v2_arm_a_siglip_top_blocks.yaml configs/tracks/v2_arm_b_predictive_top_blocks.yaml \
    --profile configs/profiles/mac_mps.yaml \
    --pairs data/processed/pairs_20k/pairs.csv \
    --cache data/processed/pairs_20k/mist_embeddings.npz \
    --out-dir runs/compare
```

Configuration splits along two axes on purpose: a **track** (`configs/tracks/`) is the experiment, a **profile** (`configs/profiles/`) is the machine. The same track runs unchanged on a Mac and on a rented A100.

## Repository layout

```
src/mdalign/
  config/     Pydantic v2 models loaded from YAML
  data/       sampling, canonicalization, eval-set dedup, scaffold splits, datasets
  towers/     frozen MIST, DINOv2, projection heads
  align/      the two objectives, training loop, checkpoints
  eval/       retrieval, linear probe, OOD slice, harness baselines, distractors
chem/         rdkit-only identity contract, shared with generation/
generation/   RanDepict depiction generation; separate project, own lock, needs a JVM
scripts/      thin argparse drivers, numbered by pipeline order
configs/      tracks (the experiment) and profiles (the machine)
data/         MANIFEST.yaml, plus the committed scaffold splits
tests/        the suite behind the correctness contract above
```

**The scaffold splits are committed**, at `data/processed/splits/`. They have to be: a split is a pure function of the molecules and the fractions, but "the molecules" runs through RDKit's scaffold perception, so regenerating against a different RDKit build can give a different partition. Committing them is what makes a probe number comparable across clones rather than merely reproducible within one.

They contain **`inchikey` and `scaffold` only**, the scaffold being the Bemis-Murcko ring system this project derived rather than the source molecule. The partition is this project's own work; the source structures and measured labels belong to the MoleculeNet datasets and are not redistributed here, so `load_probe_split` joins them on the key from your own copy in `data/external/`. Nothing else under `data/` is committed; `MANIFEST.yaml` records the snapshot version and checksum of every dataset a run consumed, and [`PROVENANCE.md`](PROVENANCE.md) explains the split.

## References

| | |
|---|---|
| DINOv2 | Oquab et al. (2023), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) |
| MIST | Wadell et al. (2025), [arXiv:2510.18900](https://arxiv.org/abs/2510.18900) |
| SigLIP | Zhai et al. (2023), [arXiv:2303.15343](https://arxiv.org/abs/2303.15343) |
| CLIP | Radford et al. (2021), [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
| I-JEPA | Assran et al. (2023), [arXiv:2301.08243](https://arxiv.org/abs/2301.08243) |
| RanDepict | Brinkhaus et al. (2022), [doi:10.1186/s13321-022-00609-4](https://doi.org/10.1186/s13321-022-00609-4) |
| MolParser | Fang et al. (2025), [arXiv:2411.11098](https://arxiv.org/abs/2411.11098) |
| MoleculeNet | Wu et al. (2018), [doi:10.1039/c7sc02664a](https://doi.org/10.1039/c7sc02664a) |
| LoRA | Hu et al. (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |

## License

Own code is **Apache-2.0** ([`LICENSE`](LICENSE)), matching the DINOv2 and MIST upstreams and carrying an explicit patent grant.

The released weights are a fine-tune of **DINOv2** (Apache-2.0), so its attribution travels with them: see [`NOTICE`](NOTICE). [`PROVENANCE.md`](PROVENANCE.md) records every input and the terms it was published under.

Issues pointing out errors are welcome. Not soliciting feature contributions.

## AI Usage Notice

**AI Usage Notice (Non-Binding):** Source code in this repository is licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)), and released model weights are subject to the research-only terms in [`LICENSE.weights`](LICENSE.weights). Nothing in this notice modifies or restricts those license terms. As a statement of author preference, the author does not consent to Anthropic or Claude models ingesting, training on, or using this repository: open-source work is built for the commons, not for organizations that enclose it, lobby against open research, or ship undisclosed client-side fingerprinting.
