# Results

Two alignment objectives, contrastive and predictive, compared under a frozen vision backbone and again under a trainable one. Everything except the objective is held identical: same molecules, same splits, same seed, same evaluation.

**Every number below is one seed unless it says otherwise.** The only error bars in the project are the 5-seed frozen 20K sweep, reported in full under [Part 1](#what-the-error-bars-there-are-actually-say). Large orderings are safe; individual probe cells are not.

Code and weights are at [molecular-depiction-alignment](https://github.com/hunter-heidenreich/molecular-depiction-alignment).

## Setup

| | |
|---|---|
| Vision tower | DINOv2 ViT-S/14 with registers (`vit_small_patch14_reg4_dinov2.lvd142m`), 21,629,952 parameters, 384-d output |
| Text tower | MIST-28M, **frozen throughout**, pooled `last_hidden_state[:, 0, :]`, 512-d output |
| Head | one linear map, 384 to 512, 197,120 parameters |
| Training data | 1M PubChem molecules, ~2M RanDepict depictions, 224px |
| Schedule | 24 epochs, batch 256 |

**Arm A, contrastive.** The SigLIP sigmoid pairwise loss, which treats every pair in the batch as an independent binary problem:

$$
\mathcal{L}_A = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}
\log \sigma\left( z_{ij}\left(t \hat{\mathbf{u}}_i^\top \hat{\mathbf{v}}_j + b\right) \right)
$$

with $`\hat{\mathbf{u}}_i`$ and $`\hat{\mathbf{v}}_j`$ the L2-normalized prediction and target, and $`t`$, $`b`$ learned. The label $`z_{ij}`$ is $+1$ when rows $i$ and $j$ are the same molecule by InChIKey and $-1$ otherwise, rather than $+1$ on the diagonal, since the set holds roughly two depictions per molecule. The bias initializes to $\log(1/(B-1))$, the log-odds that a uniformly drawn in-batch pair matches, which is a function of batch size rather than the constant the paper quotes for its own.

**Arm B, predictive.** Regress the frozen target directly, no negatives:

$$
\mathcal{L}_B = \frac{1}{B}\sum_{i=1}^{B} \text{smooth-}\ell_1\left(g_\theta(\mathbf{f}_i),  \mathbf{y}_i\right)
$$

Both in `mdalign.align.objectives`.

### The metric

Raw cosine against MIST is not a measure of alignment. MIST's embeddings occupy a narrow cone: two *unrelated* molecules sit at cosine 0.517, and a model that ignores its input and emits the training centroid scores 0.720.

So every cosine here is centered, and **each side is centered by its own training-split mean**. With $`\hat{\mathbf{u}} = g_\theta(\mathbf{f})`$ the projected image embedding and $`\mathbf{y}`$ the frozen MIST target:

$$
\mathrm{cc} = \cos\left(\hat{\mathbf{u}} - \bar{\hat{\mathbf{u}}}_{\text{train}},  \mathbf{y} - \bar{\mathbf{y}}_{\text{train}}\right)
$$

Chance is 0. Both centroids come from the **training** split; centering a held-out set by its own mean would leak that set's geometry into its own metric. Implemented in `mdalign.align.train.centered_cosine`, with the centroids built by `mdalign.eval.metrics.training_centroids`.

The "each side by its own mean" part is what carries it. The earlier version subtracted the *target* centroid from both sides:

$$
\mathrm{cc}_{\text{broken}} = \cos\left(\hat{\mathbf{u}} - \bar{\mathbf{y}},  \mathbf{y} - \bar{\mathbf{y}}\right)
$$

which is only valid while $`\lVert\hat{\mathbf{u}}\rVert \approx \lVert\mathbf{y}\rVert`$. Arm B's smooth-L1 pins the prediction at the target's scale; Arm A's loss L2-normalizes both sides internally and so constrains the output norm not at all, leaving weight decay to shrink it with nothing opposing.

Take an **oracle** predictor $`\hat{\mathbf{u}} = s \mathbf{y}`$, whose true cosine is exactly 1 for every $`s > 0`$:

| $`s`$ | $`\lVert\hat{\mathbf{u}}\rVert`$ | centered by target | centered by own mean |
|---|---|---|---|
| 1.00 | 22.28 | +1.0000 | +0.9999 |
| 0.50 | 11.14 | +0.6100 | +0.9999 |
| 0.10 | 2.23 | +0.0453 | +0.9999 |
| 0.045 | 1.00 | **-0.0103** | +0.9999 |

A *perfect* model emitting unit-norm vectors scored at chance.

On the real 20K run that defect scored a working contrastive model at **+0.1088**, inside noise of the +0.1058 image-statistics floor: a clean negative, with every pre-registered exit criterion passing. Under the corrected metric the same checkpoint scores **+0.3052**. Arm A's head emits norm 6.35 against MIST's 22.28, and weight decay had shrunk it with nothing opposing.

**A defect that lands on the registered answer is the expensive kind, and two here would have.** The metric produced precisely the clean negative described in advance as shippable. A batch-position label matrix would have depressed contrastive transfer while leaving predictive untouched, since only the contrastive loss reads other rows in the batch, and that is prediction 3.

Pre-registration stops the goalposts moving once data exists. It does nothing about a defect that happens to land on the registered answer, and it raises the cost of that case rather than lowering it, because the incentive to accept a number and stop looking is strongest exactly where the number was predicted. Neither was caught by a test. The metric was caught by asking what a perfect predictor would score under it, a question whose answer is known before it is asked.

### Three evaluation layers

1. **Retrieval** against 64-molecule galleries of **nearest-Tanimoto** distractors on ECFP fingerprints. Random distractors score near ceiling and measure nothing.
2. **Linear probe** on scaffold-split MoleculeNet tasks, from the aligned vision embedding.
3. **Out-of-distribution retrieval** on WildMol-10k, real depictions extracted from literature, evaluation only.

Layer 3 is the result. The training depictions are rendered from SMILES, and a picture drawn *from* a string carries no information the string did not already have, so the in-distribution task is closer to inverting the renderer than to reading chemistry. Transfer to depictions that came from the world is the only part that tests something.

## Pre-registration

From the plan, committed 2026-07-18, before any training run existed:

> **The claim to be supported or refuted:** whether contrastive or predictive alignment transfers better from synthetic RanDepict images to real-world depictions, measured on all three eval layers together.
>
> **Predictions, recorded in advance:**
>
> 1. Both arms will be near-ceiling on in-distribution synthetic retrieval, and that number on its own will mean almost nothing.
> 2. The arms will separate, if at all, on the WildMol-10k OOD slice and the scaffold-split linear probe. That gap is the result.
> 3. Arm B is expected to hold up better OOD, on the reasoning that regressing a fixed target cannot exploit in-batch shortcuts the way a contrastive objective can. **This is a guess and is written down so it can be wrong in public.**
>
> **What would count as a clean negative, and ships as the result:** both arms at or near chance on the OOD slice and the linear probe, with all three baselines behaving correctly. That is the finding "a frozen generic ViT aligned to a chemistry LM does not learn chemistry".
>
> **What would count as no result:** any outcome where a baseline misbehaves. Then the finding is about the code, and nothing is claimed about alignment until it is fixed.

How they came out:

| prediction | outcome |
|---|---|
| 1. near-ceiling in-distribution | **wrong.** Frozen R@1 was 0.0617 and 0.0310 against a 0.0156 chance floor; unfrozen it reaches 0.5938. Never near ceiling, in either regime |
| 2. separation shows up OOD and on the probe | **held**, in both regimes |
| 3. predictive transfers better OOD | **held frozen, reversed unfrozen**, and the mechanism named for it was wrong either way |

Prediction 1 being wrong is why in-distribution retrieval is reported throughout rather than waved off. It was registered as a number that would be uninformative, and it was not.

One caveat: the plan itself is not published here, so the date is not independently verifiable.

## Harness gates

Run before any headline number is believed.

| gate | result | reads |
|---|---|---|
| oracle retrieval (perfect predictor) | R@1 = 1.0 | harness is sound |
| MIST vs Tanimoto agreement | r = +0.42 | target is usable |
| random-embedding control | +0.0014 centered cosine | metric does not leak |
| trivial image-statistics floor | +0.0924 centered cosine (+0.1058 at 1k) | the floor a headline must clear |
| trivial 1-NN classifier | 2.9x chance, understated (see below) | image pipeline is sound |

The 1-NN multiple is the one number on this page known to be wrong, and it is wrong in the safe direction. `TrivialClassifierControl.chance` divided by the number of other *molecules* when the nearest neighbour is drawn from the other *depictions*, which overstates chance by roughly the depictions-per-molecule and understates the multiple by the same factor. At two renders apiece that is about 2x, putting the true figure near 6x rather than 2.9x. The formula is corrected in the code and pinned by a test; this table keeps what the published run actually printed, since regenerating it needs the 20K feature cache. The gate asks whether depictions of one molecule are separable at all, and it passed by a wider margin than reported.

## Part 1: with a frozen backbone, the ceiling is the representation

Three independent measurements agree that the wall is the vision features, not the data and not the objective.

| observation | value |
|---|---|
| ridge ceiling for a linear head on frozen features | +0.5034 at 20K, +0.5232 at 1M |
| gain from 20K to 1M molecules | **+0.020**, against +0.088 predicted by a log-linear law fitted at small scale |
| gain from 796K to 1.6M rows | +0.0002 |
| DINOv2 feature variance that is depiction **style** | **54.3%** |
| same-molecule vs different-molecule DINOv2 cosine | 0.857 vs 0.809 |
| Arm B at 1M against its own ridge ceiling | +0.5175 vs +0.5232 |

A linear head can reorganize what DINOv2 encodes. It cannot manufacture what DINOv2 discarded. That showed up in the probes: alignment helped where the frozen features already carried the property and did nothing at all on three of seven tasks.

**Pre-registered prediction 3 held in this regime.** The predictive arm degraded 0% from synthetic to real depictions; the contrastive arm lost 34%.

### What the error bars there are actually say

The one place in the project with repeats: 5 seeds, 20K molecules, frozen backbone, testing whether running the backbone at its native 518px beats 224. Mean plus or minus population standard deviation.

| metric | Arm A 224 | Arm A 518 | Arm B 224 | Arm B 518 |
|---|---|---|---|---|
| in-distribution R@1 | .0691 ± .0026 | **.0829 ± .0048** | .0338 ± .0005 | .0371 ± .0006 |
| OOD R@1 | .0746 ± .0027 | .0740 ± .0020 | .0365 ± .0003 | .0359 ± .0005 |
| BBBP AUC | .6749 ± .0110 | **.7155 ± .0039** | .6978 ± .0009 | **.7300 ± .0011** |
| ESOL RMSE | 1.6995 ± .025 | 1.7124 ± .012 | 1.7346 ± .035 | **1.6291 ± .020** |

**518 helps the synthetic domain and does not transfer.** In-distribution retrieval and the BBBP probe both move by multiple standard deviations; OOD retrieval moves by less than one, in both arms. That is what a rendering-specific gain looks like, and it is the reason the unfreeze was run at 224: raising resolution at the same time would have confounded a real gain with this one.

**These sigmas are the noise floor every other number is read against.** Arm A retrieval sits around .002 to .005, BBBP .004 to .011, ESOL .02 to .035. A v2 retrieval delta of +0.4 clears that by roughly two orders of magnitude, which is why the 9-16x orderings are safe on one seed. Individual probe cells, where the v2 gaps are in the hundredths, are not.

## Part 2: unfreezing the backbone

Same data, splits, seed, epochs, and batch size. Two trainable modes were swept rather than chosen: **LoRA** (rank 16 on attention projections across all 12 blocks, 442,368 trainable parameters) and **top_blocks** (top 4 of 12 blocks plus the final norm, 7,101,696 parameters).

`top_blocks` won on every layer. LoRA is also **1.84x slower per step** despite training 16x fewer parameters, because backward cost tracks how deep the pass goes, not how many parameters update: LoRA's adapters sit in every block, while `top_blocks` lets the bottom eight stay under `no_grad`. Everything below is `top_blocks`.

### Retrieval

Distractor difficulty is matched to v1 rather than assumed: median distractor Tanimoto 0.348 against 0.349 in-distribution, 0.358 against 0.358 OOD.

| | v1 frozen (A / B) | v2 Arm A | v2 Arm B |
|---|---|---|---|
| in-distribution R@1 | 0.0617 / 0.0310 | **0.5938** | 0.4963 |
| **OOD R@1** (real depictions) | 0.0410 / 0.0310 | **0.4555** | 0.2847 |
| in-distribution to OOD drop | -34% / 0% | **-23.3%** | -42.6% |

**Retrieval moves 9 to 16x**, across both arms and both splits: 9.6x and 16.0x in-distribution, 11.1x and 9.2x OOD. The other two layers move too, by smaller factors (see below); the 9-16x figure is retrieval and should not be quoted for the probe or for centered cosine.

**The OOD gate passes.** This matters because an earlier lever failed it: running the backbone at its native 518px instead of 224 improved every synthetic-image metric, several by multiple standard deviations, and moved the real-depiction metric by less than one. That lever was not teaching chemistry, it was fitting RanDepict's particular ink. Unfreezing does not behave that way.

**Pre-registered prediction 3 reverses.** Frozen, predictive held flat and contrastive dropped 34%. Unfrozen, contrastive drops 23.3% and predictive drops 42.6%, and contrastive wins OOD outright. The guess was right about the regime it was tested in and wrong about the mechanism it named: the ordering was a property of the frozen bottleneck, not of the objectives.

### Linear probe

`v2` below is one fixed checkpoint (top_blocks, Arm A, final epoch), not a per-task pick.

| task | direction | DINOv2 | v1 best arm | MIST-direct | **v2** |
|---|---|---|---|---|---|
| BBBP | up | 0.6649 | 0.7227 | 0.7662 | 0.6911 |
| ESOL | down | 1.6571 | 1.6570 *(null)* | 1.3138 | **1.1164** |
| BACE class | up | 0.7359 | 0.7601 | 0.7921 | **0.8374** |
| BACE reg | down | 1.0190 | 0.9528 | 0.9389 | **0.8191** |
| Lipophilicity | down | 1.1369 | 1.1289 *(null)* | 0.9843 | **0.9081** |
| Tox21 Aromatase | up | 0.6442 | 0.7222 | 0.7168 | **0.7667** |
| Tox21 SR-MMP | up | 0.6518 | 0.6567 *(null)* | 0.7253 | **0.7779** |

- **All three of v1's nulls break.** ESOL, Lipophilicity and SR-MMP were the evidence for "alignment only reorganizes, it cannot create." A movable backbone can acquire a property the frozen features had discarded.
- On one fixed checkpoint, **the aligned image embedding out-probes MIST-direct on 6 of 7 points**, losing only BBBP. Best-of-eight beats it 7 of 7, but that is selection over eight tries and is not the honest headline. The reading is that MIST bounds MIST-*reconstruction*, not every downstream task where vision carries independent signal.

### Alignment, and a selection rule that failed

| run | final centered cosine | best | best epoch |
|---|---|---|---|
| lora Arm A | +0.1441 | +0.4133 | **1** |
| lora Arm B | +0.7954 | +0.7954 | 24 |
| top_blocks Arm A | +0.1949 | +0.5194 | **1** |
| top_blocks Arm B | +0.8948 | +0.8949 | 23 |

The two arms have losses on different scales, so neither can be selected on its own loss without turning the comparison into a comparison of two selection procedures. Checkpoints are therefore selected on centered cosine, the single metric both arms are measured by. Neutral by construction.

**It selected epoch 1 of 24 for the contrastive arm, in both trainable modes.** Its centered cosine peaks almost immediately and decays for the rest of training while its own loss falls sevenfold and every other measure improves. In-distribution R@1 at the selected epoch is 0.2265 against **0.5938** at the final epoch, a factor of 2.6; on a random-distractor re-score the gap was 29x.

The selection rule was **not** changed after the fact. Changing a criterion after seeing which checkpoint it picked is exactly the retrofitting that pre-registration exists to prevent. Both epochs are reported instead, and the released contrastive weights are the final epoch, which the model card states plainly.

The single arm-neutral scalar the whole procedure rests on is the one that ranked an arm worst at the moment it was best. That is the clearest evidence in the project for what the comparison kept concluding: **one number cannot rank these two objectives.**

### Controls

Raw DINOv2 reproduces all seven v1 probe values exactly, MIST-direct within 0.003, and scaffold splits reproduce exactly on the rented machine.

## Limitations

- **One seed on every v2 number.** The 9-16x retrieval orderings clear the measured seed noise (Arm A retrieval sigma .002 to .005) by about two orders of magnitude. Individual probe cells and the lora-vs-top_blocks comparison do not, and several probe rows show test scores above validation, a noise signature on small scaffold-split test sets.
- **Acyclic molecules are all in train, so no probe is scored on one.** They have no Bemis-Murcko scaffold, RDKit returns an empty string, and the splitter groups them under one key and places that group whole. Being large it lands in train. That is inherent to scaffold splitting rather than a bug (a molecule with no scaffold cannot be held out by scaffold), but it is a real train/test shift on two tasks: **ESOL train is 35% acyclic against 0% of valid and test, Tox21 about 32%**. BBBP is 5.8%, BACE and Lipophilicity under 0.5%. ESOL's held-out set is entirely ring-bearing, so its RMSE says nothing about the alkanes and simple alcohols that make up a third of what the probe trained on.
- **The predictive arm is undertrained.** It was still rising at epoch 24 in both modes. `epochs: 24` was inherited from the frozen regime. Its v2 numbers are a lower bound.
- **The contrastive arm ran at batch 256** with no gradient accumulation, far below SigLIP's usual negative-pool regime. How much of a handicap that is remains untested, which matters more now that it won the deciding layer anyway.
- **Training depictions are synthetic throughout.** RanDepict images, never real ones. The OOD numbers are the honest measure of transfer.
- **Stereochemistry is not in the images.** RanDepict omits the wedge bond in roughly 80% of depictions of a stereocentre molecule, so for that slice the image genuinely does not carry information the target does. No amount of training recovers it.
- **The strict gallery is unpopulatable.** A >=90%-Tanimoto distractor gallery yields 4 usable queries in-distribution and 88 OOD on drug-like PubChem, which is itself a finding about the chemical space rather than a fixable harness detail.
- **This is not an OCSR contribution.** Reading a molecule out of a picture is a mature field (MolScribe, MolGrapher, DECIMER, Img2Mol), and the recent crop of chemistry vision-language models has occupied the topology-aware image encoder idea too. This is a controlled experiment about alignment objectives, built knowing that.

## Reproducing

The pipeline runs in stage order through the numbered drivers in `scripts/`; the README has the full table. `data/MANIFEST.yaml` records the exact snapshot and checksum of every dataset a run consumed.

**The scaffold splits are committed**, at `data/processed/splits/`. Regenerating them runs through RDKit's scaffold perception, so a different RDKit build can produce a different partition; shipping the files is what makes a probe number comparable across clones rather than merely reproducible within one. They carry **InChIKeys and Bemis-Murcko scaffolds only**, a scaffold being a ring system this project derived rather than a source row: the partition is this project's work, the molecules and their measured labels are the upstream datasets', and those are not redistributed here. Running a probe therefore needs the five source files in `data/external/` (four CSVs and a gzipped one), which `data/MANIFEST.yaml` pins by URL and checksum. See [`PROVENANCE.md`](PROVENANCE.md).

**They are this repo's splits, not anyone else's, so the probe numbers are not comparable to published MoleculeNet results.** MoleculeNet specifies scaffold splitting but ships no canonical split files; the fixed splits that do exist elsewhere partition a different molecule set. This splitter also deduplicates by InChIKey before splitting and drops rows RDKit cannot key, so BBBP is 1,971 molecules here against 2,050 published, and the committed BBBP and ESOL partitions land at 82.7/10.4/6.9 and 80.8/10.1/9.1 rather than 80/10/10 (`data/MANIFEST.yaml` records why). Every probe comparison in this document is arm against arm, or against MIST-direct and raw DINOv2, on identical splits. That is the quantity the experiment asks for, and it is the only one these numbers support.

**The 20K development set is published**, images and precomputed caches, so the full pipeline including the arm comparison can be run without standing up the JVM-based generation environment. The 1M set behind the headline numbers is not published: it is 67 GB, and `data/MANIFEST.yaml` plus the generation config is what reproduces it.

WildMol-10k is not redistributed, in any form including derived feature caches. See `PROVENANCE.md`.
