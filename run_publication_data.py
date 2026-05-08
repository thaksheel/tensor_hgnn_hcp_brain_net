import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from main.config import Params
from main.train import THEstimator 


path = r"C:\onedrive\OneDrive - Lehigh University\Lehigh\Research\Hypergraph\replicate\data"
folder_path = "./main/sample_data/"
datasets = ["citeseer-cc", "cora-cc", "pubmed-cc", "cora-ca", "dblp-ca"]
datasets = ["dblp-ca"]

dfs = []
for dataset in datasets: 
    params = Params(
        method="T-MPHN",
        dataset=dataset,
        num_layers=2,
        M=3,
        Mlst=[3, 2],  # FIXME: max recursive depth error len(Mlst) > 2
        hid_dim=64,
        epochs=100,
        lr=0.001,
        wd=0.005,
        dropout=0.65,
        train_ratio=0.6,
        valid_ratio=0.1,
        seed=42,
        cuda=-1,  # cpu=-1
    )
    print("----------> Started T-HGNN")
    th_estimator = THEstimator(None, None, None, params, display=True)
    datafile = folder_path + dataset + "/"
    # train_results = th_estimator.fit_train(datafile=datafile)
    # best_result = th_estimator.get_best_model(train_results)
    # df = th_estimator.train_results_to_df(train_results, outname=None)
    # df["dataset"] = [dataset] * len(df)
    # dfs.append(df)
    param_grid = {
        "lr": [1e-2, 1e-3, 1e-4, 1e-5],
        "wd": [5e-3, 5e-4, 5e-5, 5e-2],
        "hid_dim": [64, 128, 256, 512],
    }
    scores, params = th_estimator.exhaustive_search(param_grid, datafile=datafile)
# best_param = {'lr': 0.01, 'wd': 0.05, 'hid_dim': 64}
# best_score = 0.9

print("END")
