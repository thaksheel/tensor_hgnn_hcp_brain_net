import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from main.preprocess import Preprocess
from main.config import Params
from main.train import THEstimator


atlas = ["AAL116", "PP264", "Schaefer100"][0]
pp = Preprocess(n_rois=116, normalize="minmax")
y, nodes, edges = pp.read_data(
    target_path="./data/targets.csv",
    node_folder=f"./data/node/{atlas}",
    edge_folder=f"./data/edge/{atlas}",
    node_rep="mean",
    edge_rep="top_frequency",
    sparsity="0.5",
)
H, X, Y = pp.get_hypergraph(nodes, edges, y)
params = Params(
    method="T-MPHN",
    dataset=atlas,
    num_layers=2,
    M=3,
    Mlst=[3, 2],  # FIXME: max recursive depth error len(Mlst) > 2
    hid_dim=64,
    epochs=100,
    lr=0.01,
    wd=0.005,
    dropout=0.65,
    train_ratio=0.6,
    valid_ratio=0.2,
    seed=42,
    cuda=-1,  # cpu=-1
)
print("----------> Started T-HGNN")
th_estimator = THEstimator(X, H, Y, params, display=True)
param_grid = {
    "lr": [1e-2, 1e-3, 1e-4, 1e-5],
    "wd": [5e-3, 5e-4, 5e-5, 5e-2],
    "hid_dim": [64, 128, 256, 512],
    # "dropout": [d / 10 for d in range(0, 10, 1)]
}
scores, params = th_estimator.exhaustive_search(param_grid)
print("END")

# NOTE: ---> best_results=0.839 best_params={'lr': 0.001, 'wd': 0.0005, 'hid_dim': 256}
