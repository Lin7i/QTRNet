# QTRNet

**QTRNet: A Query-driven Target Representation Network for Infrared Small Target Detection**

## Paper

The paper is now published and available on [IEEE Xplore](https://ieeexplore.ieee.org/document/11820813).

QTRNet uses a compact set of learnable queries to gather information from
spatial features, then feeds the updated query representations back to the
feature map. This repository provides training, evaluation, and analysis
scripts for the independent-validation protocol used in the revision.

## Usage

### 1. Install dependencies

Use Python 3.10 or newer. Install PyTorch and torchvision for your CUDA version
using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/),
then install the remaining dependencies with `pip install -r requirements.txt`.
The server environment used PyTorch 2.7.1 and CUDA 12.8.

### 2. Prepare the datasets

Obtain [NUAA-SIRST](https://github.com/YimianDai/sirst),
[IRSTD-1k](https://github.com/RuiZhang97/ISNet) and
[NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection).
Arrange the downloaded images and masks as follows:

```text
data/
├── NUAA-SIRST/
│   ├── images/
│   └── masks/
├── IRSTD-1k/
│   ├── images/
│   └── masks/
└── NUDT-SIRST/
    ├── images/
    └── masks/
```

Use the exact filenames in the corresponding `splits/*.json` manifest.
Each manifest provides the fit, validation, and test assignments along with
the image and mask hashes. Dataset-specific model settings are in `configs.json`.

### 3. Train QTRNet

```sh
python run.py train --dataset NUAA-SIRST --data-root ./data --output ./runs/qtrnet_nuaa
```

The default schedule uses 1500 epochs, Adam at 0.001, batch size 8 and seed 42.
The training entry point saves the best checkpoint by validation IoU every
10 epochs, then evaluates it once on the test partition.

### 4. Evaluate a trained model

```sh
python run.py evaluate --dataset NUAA-SIRST --data-root ./data --checkpoint ./runs/qtrnet_nuaa/best.pt
```

Supply the checkpoint produced by your training run. Evaluation uses the
fused output at 256×256 and thresholds its sigmoid at 0.5. Metrics are raw
ratios. For percentage display multiply IoU, DSC and Pd by 100. For Fa in
units of 10⁻⁶ multiply the ratio by 10⁶. Object scoring uses 8-connected
components, centroid distance below 3 pixels and one-to-one matching.

## Reference

If you use this implementation, please cite the published paper:

[QTRNet: A Query-driven Target Representation Network for Infrared Small Target Detection](https://ieeexplore.ieee.org/document/11820813).

## Acknowledgments and redistribution

QTRNet adapts the nested multiscale encoder–decoder and deep supervision
from [MNHU-Net](https://github.com/Y-xiaoyang/MNHU-Net), by Xiaoyang Yuan,
Chunling Yang, Yu Chen and Yan Zhang (IEEE TAES, 2025,
[DOI 10.1109/TAES.2025.3564932](https://doi.org/10.1109/TAES.2025.3564932)).
Consult the upstream README for its additional acknowledgments. The public
upstream repository did not show a license at the time of packaging.
Confirm redistribution permission for the inherited portions before publishing.
