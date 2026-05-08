import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import os
import time
from matplotlib import pyplot as plt
import random
from sklearn.metrics import accuracy_score, f1_score
from typing import Dict, List
import seaborn as sns
import itertools

from .prepare import initialize, read_data
from .config import Params, TrainResults, TTV


class THEstimator:
    def __init__(
        self,
        X: np.ndarray,
        H: np.ndarray,
        Y: np.ndarray,
        params: Params,
        display: bool = True,
    ):
        self.X = X
        self.H = H
        self.Y = Y
        self.params = params
        self.display = display

        # Null
        self.data: Dict = None

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self.params, k, v)
        return self

    def train_results_to_df(
        self,
        train_results: list[TrainResults],
        outname: str,
        export: bool = False,
        exclude_fileds: List[str] = ["model"],
    ) -> pd.DataFrame:
        data = []
        for tr in train_results:
            d = tr.__dict__
            result = {}
            for k, v in d.items():
                if isinstance(v, TTV):
                    result[k + "_train"] = (
                        v.train.item() if isinstance(v.train, torch.Tensor) else v.train
                    )
                    result[k + "_test"] = (
                        v.test.item() if isinstance(v.test, torch.Tensor) else v.test
                    )
                    result[k + "_val"] = (
                        v.val.item() if isinstance(v.val, torch.Tensor) else v.val
                    )
                    exclude_fileds.append(k)
                result[k] = v
            data.append({k: v for k, v in result.items() if k not in exclude_fileds})
        df = pd.DataFrame(data)
        if export:
            df.to_excel(outname)
        return df

    def initialize(self, datafile: str = None):
        if datafile is not None:
            self.H, self.X, self.Y = read_data(datafile)
        self.params.input_dim = self.X.shape[1]
        self.params.num_classes = len(np.unique(self.Y))
        model, optimizer, train_idx, val_idx, test_idx, data = initialize(
            self.H, self.X, self.Y, self.params, seed_split=self.params.seed_splits
        )
        torch.manual_seed(self.params.seed_weights)
        np.random.seed(self.params.seed_weights)
        random.seed(self.params.seed_weights)
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.params.cuda)
        os.environ["PYTHONHASHSEED"] = str(self.params.seed)
        model.reset_parameters()
        idx = TTV(train=train_idx, test=test_idx, val=val_idx)
        self.data = data
        return model, optimizer, data, idx

    def fit_train(
        self,
        datafile: str = None,
    ):
        model, optimizer, data, idx = self.initialize(datafile=datafile)
        if self.params.method == "T-Spectral" or self.params.method == "T-Spatial":
            A, X = data["hypergraph"], data["X"]  # adjacency tensor
        Y = data["Y"]
        train_results: list[TrainResults] = []
        for epoch in range(self.params.epochs):
            start_epoch = time.time()
            model.train()
            optimizer.zero_grad()
            if self.params.method == "T-Spectral" or self.params.method == "T-Spatial":
                output_train = model(A, X)[idx.train]
            elif self.params.method == "T-MPHN":
                output_train = model(idx.train)
            train_loss = F.nll_loss(output_train, Y[idx.train])
            train_loss.backward()
            optimizer.step()
            train_results.append(
                self.evaluate(
                    model=model,
                    data=data,
                    idx=idx,
                    epoch=epoch,
                    duration=time.time() - start_epoch,
                    method=self.params.method,
                    M=self.params.M,
                )
            )
        return train_results

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, data: Dict, idx: TTV, **kwargs):
        Y = data["Y"]
        model.eval()
        if self.params.method == "T-Spectral" or self.params.method == "T-Spatial":
            A, X = data["hypergraph"], data["X"]
            output = model(A, X)  # transductive
            output_train, output_val, output_test = (
                output[idx.train],
                output[idx.val],
                output[idx.test],
            )
        elif self.params.method == "T-MPHN":
            output_train, output_val, output_test = (
                model(idx.train),
                model(idx.val),
                model(idx.test),
            )  # inductive

        prediction_train = output_train.max(1)[1].type_as(Y).cpu().numpy()
        prediction_test = output_test.max(1)[1].type_as(Y).cpu().numpy()
        prediction_val = output_val.max(1)[1].type_as(Y).cpu().numpy()
        tr = TrainResults(
            epoch=kwargs["epoch"],
            model=model,
            method=kwargs["method"],
            duration=kwargs["duration"],
            loss=TTV(
                train=F.nll_loss(output_train, Y[idx.train]),
                test=F.nll_loss(output_val, Y[idx.val]),
                val=F.nll_loss(output_test, Y[idx.test]),
            ),
            accuracy=TTV(
                train=accuracy_score(prediction_train, Y[idx.train].cpu().numpy()),
                test=accuracy_score(prediction_test, Y[idx.test].cpu().numpy()),
                val=accuracy_score(prediction_val, Y[idx.val].cpu().numpy()),
            ),
            f1=TTV(
                train=f1_score(prediction_train, Y[idx.train].cpu().numpy(), average="macro"),
                test=f1_score(prediction_test, Y[idx.test].cpu().numpy(), average="macro"),
                val=f1_score(prediction_val, Y[idx.val].cpu().numpy(), average="macro"),
            ),
            M=kwargs["M"],
        )
        if self.display:
            print(
                f"epoch={tr.epoch} duration={round(tr.duration,2)}s train_acc={round(tr.accuracy.train, 5)} test_acc={round(tr.accuracy.test, 5)} f1_train={round(tr.f1.train, 5)} f1_test={round(tr.f1.test, 5)} method={tr.method} "
            )
        return tr

    def get_best_model(self, train_results: List[TrainResults]) -> TrainResults:
        test_score = np.array([tr.accuracy.test for tr in train_results])
        best = np.argmax(test_score)
        return train_results[best]

    def predict(self, train_results: List[TrainResults]):
        tr = self.get_best_model(train_results)
        model = tr.model
        # TODO: complete this to fit any data beyond the self.data idx
        if self.params.method == "T-Spectral" or self.params.method == "T-Spatial":
            A, X = self.data["hypergraph"], self.data["X"]
            output = model(A, X)  # transductive
        elif self.params.method == "T-MPHN":
            output = model(None)  # inductive

    def quick_plot(self, epochs, data, **kwargs):
        plt.plot(epochs, data, marker="o", color="steelblue")
        plt.xlabel("epochs")
        plt.ylabel("data")
        if "model" in kwargs:
            plt.title(kwargs["model"])
        plt.show()

    def plot_adjacency(self, A: np.ndarray):
        plt.figure(figsize=(10, 8))
        sns.heatmap(A, cmap="grey", cbar=True)
        plt.title("adjacency matrix")
        plt.show()

    def exhaustive_search(self, param_grid: Dict, datafile:str=None):
        # TODO: need to tune on validation instead of full dataset!
        keys, values = zip(*param_grid.items())
        best_score, best_params = 0, None
        result_arr = []
        param_arr = []
        combos = list(itertools.product(*values))
        for k, combo in enumerate(combos):
            params = dict(zip(keys, combo))
            self.set_params(**params)
            train_results = self.fit_train(datafile=datafile)
            best_result = self.get_best_model(train_results)
            result_arr.append(best_result)
            param_arr.append(params)
            if best_result.accuracy.test > best_score:
                best_score, best_params = best_result.accuracy.test, params
            if self.display:
                print(f"---> params eval, best_results={best_score} best_params={best_params} progress={k+1}/{len(combos)}")
        return np.array(result_arr), np.array(param_arr)

    def grid_search(self, param_grid: Dict, maxiter: int = 50):
        best_score, best_params = 0, None
        for _ in range(maxiter):
            params = {k: random.choice(v) for k, v in param_grid.items()}
            self.set_params(**params)
            train_results = self.fit_train()
            best_result = self.get_best_model(train_results)
            if best_result.accuracy.test > best_score:
                best_score, best_params = best_result.accuracy.test, params
        return best_params, best_score
