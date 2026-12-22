# PCNet for bitemporal SAR flood mapping

PCNet combines changes in measured dual-polarization SAR intensity with two distributional features. Predictive KL measures the overall difference between dates. Signed differences of the cumulative scattering effect function (CSEF) describe how the weights of GIG mixture components shift across intensity thresholds. A consistency branch compares the responses across thresholds and polarizations. A dual-path correction head refines low-confidence predictions using historical water occurrence.

This repository contains the segmentation model, feature normalization, CSEF evaluation, four fitted parameter sets and offline tests. Inference starts from prepared four-look windows with either distributional features or pixelwise GIG posteriors. SAR calibration, co-registration, posterior estimation and training are separate steps.

## Quick start

Tested with Python 3.10, PyTorch 2.6, NumPy 1.26 and SciPy 1.15 on CPU. Run from the repository root in a Python environment.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

The example uses synthetic inputs. It should report an output shape of (1, 1, 128, 128), finite probabilities and zero detections in the GSW-excluded area. The tests verify saved tensor hashes, the threshold grouping, temporal signs, routing, spatial balancing and all four models.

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
- With `params`, a supplied `kl` map avoids the need for D4-GIG at inference. Otherwise, make the external `d4gig.predictive_kl` module importable. The code evaluates four-look KL separately for VV and VH using the posterior predictive distributions of new observations.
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

The paper reports the arithmetic mean of the metrics for the two seeds. Each metric uses pooled pixel counts within a dataset. Checkpoint selection and evaluation used the same screened test windows. The scores describe those windows and should not be interpreted as independent estimates on unseen events. Both input profiles depend on the corresponding D4-GIG estimation pipeline. The distribution estimator, raw imagery, GSW rasters and annotations are not bundled.

The four exported models were checked against the training implementation on the first four evaluation windows of each dataset. Initial and corrected probabilities and the final masks matched exactly on CPU with the same standardized inputs. These checks cover 16 window–model pairs, not a new full-dataset evaluation.

## Data sources

[UrbanSARFloods](https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/tree/main) and [Kuro Siwo](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) provide the source imagery. The historical water mask uses [JRC Global Surface Water](https://global-surface-water.appspot.com/download) occurrence v1.4 (1984–2021). The paper uses screened subsets. Raw files from these portals require preprocessing before inference.
