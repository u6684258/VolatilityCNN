# VolatilityCNN

Experiment files. For explainations and experiment results please refer to the paper.

root
- -| Trainer_new_1dcnn.py: CNNPred-2D model based on http://arxiv.org/abs/1810.08923.
- -| Trainer_new_lstm.py: CNN-Aggr-lstm model and Resnet-lstm model.
- -| Trainer_new_no_kfold.py: naive-CNN, CNN-Aggr and affine models.
- -| Experiments.py: The experiment config file. Executive file of experiments.
- -| Experiments_p2.py: Executive file of experiments for the second GPU.
- -| Generate_dataset.py: Generate image representation of order flows.
- -| get_data.py: Obtains Binance trading data and orderbook data through Binance Historical Dataset API.
- -| simulations.py: Real-market data simulation based on forecast of volatility. Executive file of simulations.
- -| simulations.py: Executive file of simulations for the second GPU.
