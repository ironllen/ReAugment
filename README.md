# ReAugment

Reference implementation of **ReAugment: Targeted Few-Shot Time Series Augmentation via Model Zoo-Guided Reinforcement Learning** (ICML 2026).

ReAugment is a targeted data augmentation framework for few-shot time series forecasting. It uses prediction-error variance across a forecasting model zoo to identify overfit-prone anchor samples, trains a Variational Masked Autoencoder (VMAE) on these anchors, and finetunes the VMAE prior with model-zoo-guided Group Relative Policy Optimization (GRPO). The generated samples are combined with the original few-shot data to train the final forecasting model.

## Setup

We recommend Python 3.11 and a CUDA-capable GPU.

```bash
conda create -n reaugment python=3.11 -y
conda activate reaugment
pip install -r requirements.txt
```

## Data

Download the standard long-term forecasting datasets following the [Time-Series-Library instructions](https://github.com/thuml/Time-Series-Library#prepare-data), and place them under `dataset/`:

```text
dataset/
+-- ETT-small/
|   +-- ETTh1.csv
|   +-- ETTh2.csv
|   +-- ETTm1.csv
|   +-- ETTm2.csv
+-- electricity/electricity.csv
+-- exchange_rate/exchange_rate.csv
+-- traffic/traffic.csv
+-- weather/weather.csv
```

Dataset paths can also be changed in `configs/reaugment_config.json`.

## Usage

Run ReAugment on one dataset:

```bash
python run_reaugment.py --datasets ETTh1 --mode reaugment
```

Run all configured datasets:

```bash
python run_reaugment.py --datasets all --mode reaugment
```

Use `--allow_cpu_fallback` to run without CUDA.

## Repository Structure

```text
configs/          Dataset presets and runtime configuration
data_provider/    Time series data loaders
layers/           Transformer layers
model/            Forecasting and variational models
reaugment/        ReAugment training pipeline
utils/            Metrics and supporting utilities
run_reaugment.py  Command-line entrypoint
```

## Citation

```bibtex
@inproceedings{yuan2026reaugment,
  title     = {ReAugment: Targeted Few-Shot Time Series Augmentation via Model Zoo-Guided Reinforcement Learning},
  author    = {Yuan, Haochen and Wang, Yutong and Chen, Yihong and Wang, Yunbo and Yang, Xiaokang},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306}
}
```
