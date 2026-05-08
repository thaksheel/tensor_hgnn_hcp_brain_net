import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

from main.preprocess import Preprocess
from main.config import Params
from main.train import THEstimator


atlas = ["AAL116", "PP264", "Schaefer100"] 
outfiles = [
    "./exports/a116_results2.xlsx",
    "./exports/p264_results2.xlsx",
    "./exports/s100_results2.xlsx",
]
rois = [116, 264, 100]
for k, a in enumerate(atlas): 
    pp = Preprocess(n_rois=rois[k], normalize="minmax")
    y, nodes, edges = pp.read_data(
        target_path="./data/targets.csv",
        node_folder=f"./data/node/{a}",
        edge_folder=f"./data/edge/{a}",
        node_rep="mean",
        edge_rep="top_frequency",
        sparsity="0.5",
    )
    H, X, Y = pp.get_hypergraph(nodes, edges, y)
    params = Params(
        method="T-MPHN",
        dataset=a,
        num_layers=2,
        M=6,
        Mlst=[6, 3],  # FIXME: max recursive depth error len(Mlst) > 2
        hid_dim=64,
        epochs=200,
        lr=0.01,
        wd=0.005,
        dropout=0.65,
        train_ratio=0.6,
        valid_ratio=0.1,
        seed=42,
        cuda=0,  # cpu=-1
    )
    print("----------> Started T-HGNN")
    th_estimator = THEstimator(X, H, Y, params, display=True)

    train_results = th_estimator.fit_train()
    best_result = th_estimator.get_best_model(train_results)
    df = th_estimator.train_results_to_df(train_results, outname=None)
    df.to_excel(outfiles[k])
print("END")
