# Autoregressive MLP for Structural Dynamic Response Prediction

PyTorch implementation of a plain multilayer perceptron (MLP) for structural response-history prediction with explicit temporal inputs and autoregressive response feedback.

Accompanying manuscript: *Revisiting Fully Connected Networks for Structural Dynamic Response Prediction through Autoregressive Modeling*, by Bingxu Liao, Shiqiao Meng, and Ying Zhou.

At each prediction step, the MLP receives past excitation, prescribed excitation over the prediction interval, and past response. It predicts the next response block, which is fed back to generate the complete response history.

## Quick start

### 1. Open the repository

Clone the repository, or extract the source-code archive and open a terminal in its root directory:

```bash
git clone https://github.com/tjlbx/autoregressive-mlp-paper.git
cd autoregressive-mlp-paper
```

Run all subsequent commands from this directory.

### 2. Install dependencies

Install PyTorch using the [official installation instructions](https://pytorch.org/get-started/locally/), selecting a build compatible with your operating system and GPU. Install the remaining dependencies:

```bash
python -m pip install numpy matplotlib pyyaml
```

Verify that the dependencies can be imported:

```bash
python -c "import torch, numpy, matplotlib, yaml; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The required packages are PyTorch, NumPy, Matplotlib, and PyYAML. The scripts use the CUDA device selected by `cuda_device_id` when CUDA is available and otherwise use the CPU.

### 3. Train the TUL-EP-EQ example

The TUL-EP-EQ data are included in this repository. Run:

```bash
python train_plain_autoregressive_mlp.py --config tul_ep_eq_selected
```

The supplied configuration trains for 200 epochs and saves `checkpoints/tul_ep_eq_selected_l100_k100_e200/pth/model_epoch200.pth`, together with the fitted standardization statistics. Training must finish before running the next command; pretrained weights are not supplied.

### 4. Evaluate complete response histories

```bash
python infer_plain_autoregressive_mlp.py --config tul_ep_eq_selected
```

The inference script loads the checkpoint named by `inference_checkpoint`, generates complete autoregressive response histories, and reports test Pearson correlations. Prediction plots and logs are saved as described under [Outputs](#outputs).

## Repository layout

```text
autoregressive-mlp-paper/
├── README.md
├── train_plain_autoregressive_mlp.py
├── infer_plain_autoregressive_mlp.py
├── config/
│   └── config_<suffix>.yaml
└── data/
    ├── TUL-EP-EQ/
    │   ├── train/
    │   ├── validation/
    │   ├── test/
    │   └── split_manifest.json
    ├── TZB-EP-EQ/
    │   ├── train/
    │   └── test/
    ├── SNB91-EL-EQ/       # Download data separately
    └── SNB91-EL-Wind/     # Download data separately
```

## Data

### Availability

The Tongji University Library (`TUL-EP-EQ`) and Tongji Zhonghe Building (`TZB-EP-EQ`) datasets are included under `data/`.

Download the Shanghai North Bund earthquake and wind datasets from [Zenodo](https://doi.org/10.5281/zenodo.24663542):

```text
autoregressive_mlp_snb91_data.zip
```

Extract the archive and copy the two dataset directories into `<repository>/data/`:

```text
data/SNB91-EL-EQ/train/*.txt
data/SNB91-EL-EQ/validation/*.txt
data/SNB91-EL-EQ/test/*.txt
data/SNB91-EL-Wind/train/*.txt
data/SNB91-EL-Wind/test/*.txt
```

### File format

Each `.txt` file contains one complete excitation-response record, with rows representing time steps and columns representing channels. The configuration specifies:

- `load_cols`: excitation or load columns.
- `disp_cols`: structural response columns; this retained configuration key is not restricted to displacement.
- `delimiter`: `null` for whitespace-separated files, or `"\t"` for tab-separated files.

Column indices follow Python conventions: indexing starts at 0, and negative indices count backward from the final column. For example, `load_cols: [-1]` selects the last column and `disp_cols: [-2]` selects the penultimate column.

### Record-level splits

Records are separated before sliding-window extraction. Windows do not cross record boundaries.

**TUL-EP-EQ** uses an explicit validation directory through `validation_dir: validation`:

| Split | Directory | Records | Time steps |
|---|---|---:|---:|
| Training | `data/TUL-EP-EQ/train/` | 160 | 805,920 |
| Validation | `data/TUL-EP-EQ/validation/` | 10 | 30,729 |
| Test | `data/TUL-EP-EQ/test/` | 30 | 107,053 |

Record membership and file hashes are listed in the [split manifest](data/TUL-EP-EQ/split_manifest.json).

**SNB91-EL-EQ** also uses `validation_dir: validation`, with 15 training, 3 validation, and 3 test records in separate directories. Its 21 records are numbered from `1.txt` to `21.txt`; each consecutive group of three contains the major, moderate, and minor intensity levels of one ground motion.

**SNB91-EL-Wind and TZB-EP-EQ** omit `validation_dir`. The training script sorts the `.txt` filenames in `data/<data_tag>/train/`, uses the first `train_num` records for training, and uses the remaining records for validation. Test records are read separately from `data/<data_tag>/test/`. SNB91-EL-Wind uses 2 training, 1 validation, and 1 test record. TZB-EP-EQ uses 160 training, 7 validation, and 25 test records (136,359 test time steps). Record membership and file hashes for TZB-EP-EQ are listed in the [split manifest](data/TZB-EP-EQ/split_manifest.json).

When an explicit validation directory is configured, the training directory must contain exactly `train_num` records. Both modes require a non-empty validation split; explicit training and validation directories must have no shared record filenames.

## Configurations

The `--config` argument is the suffix between `config_` and `.yaml`. For example, `--config tul_ep_eq_selected` reads `config/config_tul_ep_eq_selected.yaml`.

| Dataset / `data_tag` | Config suffix | Example `(L, K)` | Manuscript representative `(L, K)` | Input / response channels |
|---|---|---|---|---|
| SNB91-EL-EQ | `snb91_el_eq_selected` | (500, 10) | (500, 2) | 2 / 2 |
| SNB91-EL-Wind | `snb91_el_wind_selected` | (10, 2) | (50, 2) | 194 / 194 |
| TZB-EP-EQ | `tzb_ep_eq_selected` | (500, 40) | (500, 40) | 1 / 1 |
| TUL-EP-EQ | `tul_ep_eq_selected` | (100, 100) | (2000, 20) | 1 / 1 |

The supplied configurations are runnable examples of the MLP formulation. Adjust `L` and `K` to use another temporal setting.

`L` is the history length and `K` is the prediction-block length, both in time steps. `data_tag` selects the dataset directory, while `tag` names the experiment's output directories. Use a distinct `tag` when changing an experiment's configuration so that its checkpoints, standardization statistics, and outputs remain together.

## Model and prediction protocol

Using Python's end-exclusive slice notation, the input and target at time step `t` are:

```text
input  = concat(x[t-L:t], x[t:t+K], y[t-L:t])
target = y[t:t+K]
```

Each window is flattened before concatenation. With `d_x` excitation channels and `d_y` response channels, the MLP has `(L + K) * d_x + L * d_y` inputs and `K * d_y` outputs. Its three hidden layers have widths `[512, 1024, 512]` and GELU activations, followed by a linear output layer. There are no residual connections or internal normalization layers.

- **Preprocessing:** Each record is prefixed with `L` physical zero values before standardization. Per-channel means and standard deviations are fitted to the padded training records only and saved for inference. Validation and test records use these same statistics.
- **Training:** Windows are extracted with stride 1. Ground-truth response history supplies the response input, and MSE is computed on the predicted response block. All examples use Adam, weight decay `1e-5`, 200 epochs, and cosine annealing to a minimum learning rate of `5e-8`; batch size and initial learning rate are set in each YAML file.
- **Inference:** The complete excitation record is prescribed. Predicted response blocks are fed back into subsequent inputs, and the window advances by `K` steps. For a final partial block, unavailable excitation entries are filled with zero in standardized coordinates, and predictions are truncated to the original record length.
- **Evaluation:** Predictions are inverse-standardized. Pearson correlation is calculated separately for each complete test record and response channel, then averaged over those values. The supplied configurations evaluate `model_epoch200.pth`.

The validation loss printed during training is the teacher-forced block MSE; it is not a full-rollout validation correlation.

## Outputs

The scripts create the required output directories automatically:

| Output | Path |
|---|---|
| Training log | `log/<tag>/training.log` |
| Training and validation loss curves | `loss_curve/<tag>/loss_curve1.png` |
| Excitation standardization statistics | `checkpoints/<tag>/scale/load_scaler.pkl` |
| Response standardization statistics | `checkpoints/<tag>/scale/top_scaler.pkl` |
| Model weights | `checkpoints/<tag>/pth/model_epoch*.pth` |
| Test prediction and error plots | `inference/<tag>/*.png` |
| Test correlations | Console output and `inference.log` in the repository root |

Before inference, check that `inference_checkpoint` names an existing weight file under `checkpoints/<tag>/pth/`. Inference also requires both scaler files from the same training run.

## Using your own data

Create `data/my_dataset/train/` and `data/my_dataset/test/`, with one `.txt` file per complete record. For a split drawn from the training directory, create `config/config_my_dataset.yaml` with the following complete example and adjust its columns and settings:

```yaml
tag: my_dataset_mlp_l100_k10_e200
data_tag: my_dataset
L: 100
K: 10
hidden_dims: [512, 1024, 512]
BATCH_SIZE: 256
EPOCHS: 200
cuda_device_id: 0
train_num: 80
load_cols: [0]
disp_cols: [1]
plot_interval: 10
save_interval: 200
inference_checkpoint: model_epoch200.pth
scale: true
learning_rate: 5e-4
delimiter: null
num_workers: 0
```

This example omits `validation_dir`: at least 81 records are required in `train/`, with the first 80 sorted filenames assigned to training and the remainder to validation. If adapting the TUL configuration, remove its `validation_dir` field to use this mode. Alternatively, create `data/my_dataset/validation/`, add `validation_dir: validation`, and place exactly `train_num` training records in `train/`.

Train and then evaluate:

```bash
python train_plain_autoregressive_mlp.py --config my_dataset
python infer_plain_autoregressive_mlp.py --config my_dataset
```
