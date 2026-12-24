# PCNet

**PCNet: Learning from Pixelwise Distribution Changes for SAR Flood Mapping**

[Preprint with supplement](https://yufan-cai.github.io/papers/PCNet.pdf) · [Quick start](#quick-start) · [Input format](#predict-one-window) · [Paper experiments](#checkpoints-and-evaluation) · [Citation](#citation) · [Reproduction only](#reproduction-only)

This manuscript has been submitted to IEEE Geoscience and Remote Sensing Letters (GRSL) for possible publication. The preprint, code, and model weights may be revised during peer review or in subsequent updates.

PCNet combines changes in measured dual-polarization SAR intensity with two distributional features. Predictive KL measures the overall difference between dates. Signed differences of the cumulative scattering effect function (CSEF) describe how the weights of GIG mixture components shift across intensity thresholds. A consistency branch compares the responses across thresholds and polarizations. A dual-path correction head refines low-confidence predictions using historical water occurrence.

This repository contains the segmentation model, feature normalization, CSEF evaluation, four fitted parameter sets and offline tests. Inference starts from prepared four-look windows with either distributional features or pixelwise GIG posteriors. SAR calibration, co-registration, posterior estimation and training are separate steps.

## Reproduction only

> [!IMPORTANT]
> **Anyone may read these materials. Use of the code and weights is limited to noncommercial reproduction and verification of the PCNet paper and supplement. Public reports of results must cite the [preprint](https://yufan-cai.github.io/papers/PCNet.pdf).**

### Limited permission

This notice covers the original PCNet code, pretrained weights and documentation to the extent of the rights held by the respective rights holders. Solely to reproduce or verify the reported experiments for noncommercial purposes, you may download a local copy, make necessary local compatibility changes, run inference and evaluation, and report your own findings, including negative results.

Any other use requires **prior written permission** from the relevant rights holders. This includes general research, development of new methods or models, fine-tuning, distillation, redistribution of original or modified code or weights, sublicensing, operational deployment, hosted services, consulting and commercial R&D, even if unpaid or internal. Citation, public availability and publication of the paper grant no further rights.

This notice preserves rights under applicable law, the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) (including viewing and forking on GitHub) and existing valid licenses. D4-GIG, third-party software and datasets remain subject to their own terms. To request additional rights, [contact the authors](https://yufan-cai.github.io/#contact) with the revision, materials and proposed use.

## Quick start

Use a fresh Python environment and run these commands from the repository root. The reference setup used Python 3.10, PyTorch 2.6.0+cu124, NumPy 1.26.4 and SciPy 1.15.3. The example and tests run offline on CPU after installation.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

The example uses synthetic inputs. It should report an output shape of (1, 1, 128, 128), finite probabilities and zero detections in the GSW-excluded area. The tests cover file integrity, input validation, temporal signs, threshold grouping, spatial balancing and all four models.

Use trusted code, model files and numeric inputs. The loader checks the model bytes against [SHA256SUMS](weights/SHA256SUMS) before restricted PyTorch loading. The checksums detect changes relative to that manifest. Keep the manifest and code from a trusted revision.

## Predict one window

```sh
python predict.py input.npz output.npz --dataset urban --seed 42 --device cpu
```

Use `--dataset siwo` for Kuro Siwo. The supported seeds are 42 and 43. Set `--device cuda:0` if supported. Choose a new output filename for each run. The CLI never overwrites an existing file.

The input is a NumPy NPZ containing the following aligned arrays. All two-channel features use **VV first, VH second**. Set H and W to 128 for the UrbanSARFloods protocol or 112 for Kuro Siwo. Use calibrated four-look **intensities**, not amplitudes. Convert linear intensity to dB with `10 * log10(power)`. For the screened Kuro Siwo data, preprocessing included 2 × 2 averaging in linear units, polarization-specific intensity scaling and a cap of 5 before conversion. The model does not repeat these operations.

| Array | Shape | Values |
| --- | --- | --- |
| `pre_db` | 2 × H × W | Pre-event VV and VH in dB |
| `post_db` | 2 × H × W | Flood-date VV and VH in dB |
| `gsw` | H × W | Global Surface Water occurrence in percent, 0–100. Use NaN for unknown pixels. |
| `kl` | 2 × H × W | Nonnegative KL of predictive intensity distributions, flood date relative to pre-event. Supply raw KL before log1p. |
| `csef` | 16 × H × W | Eight grouped signed CSEF changes for VV followed by eight for VH, before standardization |

For example, once these arrays have been computed, save them with

```python
import numpy as np

np.savez_compressed("input.npz", pre_db=pre_db, post_db=post_db,
                    gsw=gsw, kl=kl, csef=csef)
```

The output NPZ contains three H × W maps. `initial` is the backbone probability and `probability` is the corrected probability before masking. `flood` is the final Boolean mask. PCNet applies a strict probability threshold above 0.5 and sets pixels with valid GSW occurrence above 60% to background. Missing GSW values do not trigger this exclusion.

### Starting from posteriors

Supply `params` in place of `csef` to calculate grouped CSEF changes from GIG posteriors. The shape is (2, 2, 3, H, W), indexed by date (pre, flood), polarization (VV, VH) and parameter (alpha, gamma, lambda). The density is proportional to x^(alpha − 1) exp[−(gamma/x + lambda x)/2], with x in linear units and positive gamma and lambda.

- The default CSEF calculator solves the component-mean equation by bisection. For the interpolation path used in the experiments, add `--lookup`. Table construction takes time and about 135 MiB for the two main arrays. For repeated use, build a single `pcnet.csef.CSEFTable()` and pass it to `distribution_features` as `table`. Direct evaluation and interpolation can produce slightly different results.
- With `params`, supplying `kl` avoids the need for D4-GIG at inference. If you omit `kl`, the external `d4gig.predictive_kl` module must be importable. [D4-GIG](https://github.com/YuFan-Cai/D4-GIG#reproduction-only) has separate terms. Obtain any necessary authorization before using it for PCNet. The Kuro Siwo experiment used a dedicated four-look estimator, so the public single-look AIR model is not a substitute. The code evaluates four-look KL separately for VV and VH using the posterior predictive distributions of new observations.
- Each polarization uses the 13 thresholds in [stats.json](pcnet/stats.json). At each threshold the post-event value minus the pre-event value is computed first. Index j from 0 through 12 belongs to group floor(8j/13). Each group is averaged before scaling. The KL and intensity statistics, thresholds and CSEF scales are dataset-specific.

### Python interface

```python
import numpy as np
import torch
from pcnet import load_model, prepare

model = load_model("urban", seed=42)
with np.load("input.npz", allow_pickle=False) as x:
    inputs = prepare("urban", x["pre_db"], x["post_db"], x["kl"], x["csef"], x["gsw"])
with torch.inference_mode():
    prediction = model(*inputs)
print(prediction.flood.sum().item())
```

For batched inputs, concatenate corresponding tensors returned by `prepare` along dimension 0. The correction balance is computed per window. Changing window size, position or padding may therefore affect the result.

## Checkpoints and evaluation

| Profile | Seed | Backbone epoch | Correction epoch |
| --- | ---: | ---: | ---: |
| urban | 42 | 47 | 7 |
| urban | 43 | 51 | 14 |
| siwo | 42 | 5 | 10 |
| siwo | 43 | 5 | 25 |

Each checkpoint contains only named PyTorch tensors. It combines one 1,824,505-parameter backbone with its 2,298-parameter correction head, including both adaptive gates. Each gate adjusts the log odds by at most 2. [Provenance](weights/provenance.json) records the hashes of the original paired checkpoints. [SHA256SUMS](weights/SHA256SUMS) lists the exported files.

For each seed, pool pixel counts across the test windows of one dataset before computing the metrics. Report the arithmetic mean across seeds 42 and 43. The ± values for IoU give the sample standard deviation across the two seeds, in percentage points. Checkpoint selection and evaluation used the same screened test windows. The scores describe those windows and should not be interpreted as independent estimates on unseen events. Both input profiles depend on the corresponding D4-GIG estimation pipeline. The distribution estimator, raw imagery, GSW rasters and annotations are not bundled.

### Relating the outputs to the paper

| Paper result | How to evaluate |
| --- | --- |
| Table I, PCNet w/o head | Threshold `initial` above 0.5 and apply the same GSW exclusion as for `flood`. |
| Tables I and II, PCNet | Use `flood` from each of the two seeds. Pool pixel counts before calculating each seed's scores. |
| Fig. 2, PCNet w/o head | Use the uncorrected seed 42 predictions with the GSW exclusion. |
| Fig. S1, regional flood maps | Mosaic adjacent test windows with the full seed 42 model and a common GSW mask. Count each cell once. |
| Fig. S2, Hurricane Harvey | Use the full seed 42 model for each date (Kuro Siwo on 29 August 2017 and UrbanSARFloods on 30 August). Compare only the shared footprint with the same GSW mask. |

For Fig. S2, multiply the linear intensities of both Kuro Siwo GRD images by 1.817 for VV and 2.162 for VH before clipping at 5. These factors apply specifically to that case.

The authors checked all 1,000 UrbanSARFloods and 2,000 Kuro Siwo test windows with both seeds on an RTX 2080 Super. With batches of four in the original test order, the corrected TP, FP, FN and TN counts matched the archived counts for all 6,000 window–model pairs. Single-window and other batch sizes can change decisions very close to 0.5. Record the batch size, hardware and software versions when comparing results.

The synthetic example checks the interface. Repeating the full evaluation requires the corresponding screened windows, distributional inputs, GSW masks and labels. This inference repository does not include the training histories, prepared evaluation sets, result tables or third-party models.

## Data sources

[UrbanSARFloods](https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/tree/main) and [Kuro Siwo](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) provide the source imagery. The historical water mask uses [JRC Global Surface Water](https://global-surface-water.appspot.com/download) occurrence v1.4 (1984–2021). The paper uses screened subsets. Raw files from these portals require preprocessing before inference.

## Citation

When publicly reporting results obtained under this permission, you must cite the [PCNet preprint](https://yufan-cai.github.io/papers/PCNet.pdf). Please include the code revision, dataset and seeds so others can compare results. [Citation metadata](CITATION.cff) is available.

YuFan Cai, JingYuan Wang, YuCheng Huang, Nur Mohammad Farda, Josaphat Tetuko Sri Sumantyo, and Projo Danoedoro. *PCNet: Learning from Pixelwise Distribution Changes for SAR Flood Mapping*. Author preprint with supplementary material, 2026.

---

*Codex (GPT-6) assisted with optimizing, maintaining and verifying the original code in this repository.*
