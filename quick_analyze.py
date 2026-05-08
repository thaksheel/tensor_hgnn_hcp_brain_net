import numpy as np
import pandas as pd

files = [
    "./exports/a116_results1.xlsx",
    "./exports/p264_results1.xlsx",
    "./exports/s100_results1.xlsx",
    "./exports/a116_results2.xlsx",
    "./exports/p264_results2.xlsx",
    "./exports/s100_results2.xlsx",
]
data = []
for file in files:
    df = pd.read_excel(file)
    s = int(file.split("_results")[1][0])
    sparsity = 0.5 if s == 2 else 0.2
    data.append(
        {
            "f1": df.f1_test.max(),
            "accuracy": df.accuracy_test.max(),
            "sparsity": sparsity,
            "dataset": file.split("exports/")[1][:4],
            "M": df.M.min(),
            "duration/min": df.duration.sum() / 60,
            "epoch": df.epoch.max() + 1,
        }
    )
df = pd.DataFrame(data)
df.to_excel("./exports/quick_results.xlsx", index=False)
print(df)
print("END")
