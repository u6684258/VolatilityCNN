# VolatilityCNN

Can an image of the Bitcoin order book help predict how volatile the market will be over the next minute? VolatilityCNN explores this question using historical **BTC/USDT** trades and order book snapshots from Binance. The experiments compare neural networks trained on order flow images, aggregate market features, or both.

## Forecasting task

Each five-minute interval is split into an observation window and a forecast window.

| Window | Purpose |
| --- | --- |
| First four minutes | Encode order book depth and trades as a 240 × 240 image with three channels, and compute aggregate features. |
| Final minute | Calculate realised volatility from one-second trade prices to use as the prediction target. |

The target is the square root of the sum of squared log returns within the final minute, scaled by 1,000. For example, the model uses observations from 12:00 up to 12:04 to forecast volatility from 12:04 up to 12:05. The training code evaluates relative forecast errors using root mean squared percentage error (RMSPE).

## Models

| Training script | Models |
| --- | --- |
| [Trainer_new_no_kfold.py](Trainer_new_no_kfold.py) | Naive CNN, CNN-Aggr and affine baselines |
| [Trainer_new_lstm.py](Trainer_new_lstm.py) | CNN-Aggr-LSTM and ResNet-LSTM |
| [Trainer_new_1dcnn.py](Trainer_new_1dcnn.py) | CNNPred-2D, adapted from [CNNPred](https://arxiv.org/abs/1810.08923) |

## Run a one-day experiment

Run the commands from the repository root. The scripts use relative paths and expect the raw data and generated inputs in folders **alongside** the repository.

### 1. Install dependencies

Use a Python environment with a compatible PyTorch and torchvision pair. The example below assumes a CUDA-enabled installation with a GPU available as `cuda:0`.

```bash
python -m pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow tqdm joblib
```

### 2. Prepare historical data

For the default 8 January 2021 example, provide both daily CSV files at these paths:

```text
../raw_data/BTCUSDT/BTCUSDT_S_DEPTH/BTCUSDT_S_DEPTH_20210108.csv
../raw_data/BTCUSDT/BTCUSDT-trades/BTCUSDT-trades-2021-01-08.csv
```

See [get_data.py](get_data.py) for the original Binance download example and [generate_dataset.py](generate_dataset.py) for the expected CSV formats.

### 3. Generate inputs and train

```bash
python generate_dataset.py
python Trainer_new_no_kfold.py
```

The generator writes image arrays, aggregate features and volatility targets under `../input/`. The trainer redirects its output to a dated `script_log-all-*.txt` file in the working directory.

## Multi-day experiments

[experiments.py](experiments.py) runs the aggregate and recurrent trainers over consecutive date pairs. [experiments_p2.py](experiments_p2.py) provides a second experiment schedule. Set the date lists to match the data you have generated. The default schedule in `experiments.py` starts on 1 January, while the standalone generator starts on 8 January. Dataset generation is commented out in the experiment runner.

```bash
python experiments.py cuda:0
```

## Historical simulation

[simulations.py](simulations.py) compares four versions of a hedging strategy using realised volatility, model forecasts, historical volatility or no volatility adjustment. The realised-volatility series uses future information and serves as a reference for interpreting the forecasts.

The default simulation covers 9–14 January 2021. Each day requires the previous day's `custom_aggregate_1_YYYY-MM-DD.pt` checkpoint in the working directory, the current day's raw data and the corresponding minute-level targets under `../input/targets/recur/`. Once these are available, run `python simulations.py` to write daily CSV files with the four series.
