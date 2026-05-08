import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

from main.preprocess import Preprocess
from main.config import Params
from main.train import performance_process, main


results = {
    "model": [],
    "datafile": [],
    "val_acc": [],
    "test_acc": [],
}
files = ["citeseer-cc", "cora-ca", "cora-cc", "dblp-ca", "pubmed-cc"]
files = ["citeseer-cc"]
models = ["T-MPHN", "T-Spatial", "T-Spectral"]
models = ["T-MPHN"]
performances_df = []
for model in models:
    print(f"model: {model}")
    for file in files:
        params = Params(
            model=model,
            dataset=file,
            num_layers=1 if model == "T-Spectral" else 2,
            Mlst=[3] if model == "T-Spectral" else [3, 3],
            hid_dim=64,
            epochs=5,
        )
        datafile = "./main/sample_data/" + file + "/"
        best_val_acc, best_test_acc, performance = main(
            datafile=datafile,
            X=None, 
            Y=None, 
            H=None, 
            args=params,
        )
        performances_df.append(
            performance_process(
                performance,
                export=False,
                outname=f"./exports/performance_{model}_{file}.xlsx",
            )
        )
        results["datafile"].append(file)
        results["model"].append(model)
        results["val_acc"].append(best_val_acc)
        results["test_acc"].append(best_test_acc)
        print(f">> dataset: {file}  val_acc={best_val_acc}  test_acc={best_test_acc}")
df = pd.DataFrame(results)
# df.to_excel("./exports/thgnn_results2.xlsx", index=False)
print("END")
