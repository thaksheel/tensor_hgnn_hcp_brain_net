import argparse
from dataclasses import dataclass, field
from typing import List, Literal, Any 
import torch 
import itertools
import random 


def parse():
    """
    adds and parses arguments / hyperparameters
    """
    p = argparse.ArgumentParser(
        description="TensorHyperGNNs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data_type",
        type=str,
        default="new",
        help="data type (coauthorship/cotation/3dObject/new)",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="House",
        help="dataset name (e.g.: cora/dblp for coauthorship, cora/citeseer/pubmed for cocitation, ModelNet40/NTU for 3dObject, House/Walmart for new)",
    )
    p.add_argument(
        "--hyperG_norm",
        type=bool,
        default=False,
        help="whether normalize hypergraph adjacency tensor",
    )
    p.add_argument(
        "--model",
        type=str,
        default="T-MPHN",
        help="T-HyperGNN models(T-Spectral, T-Spatial, T-MPHN)",
    )
    p.add_argument(
        "--self_loop",
        type=bool,
        default=False,
        help="whether add self loop to hypergraph",
    )
    p.add_argument(
        "--num_layers", type=int, default=1, help="number of HyperGNN layers"
    )
    p.add_argument(
        "--hid_dim",
        type=int,
        default=256,
        help="the dimension of embeddings at the hidden layer",
    )
    p.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="dropout probability after each HyperGNN layer",
    )
    p.add_argument(
        "--layernorm", type=bool, default=True, help="whether use layer normalization"
    )
    p.add_argument(
        "--batchnorm", type=bool, default=True, help="whether use batch normalization"
    )
    p.add_argument("--lr", type=float, default=0.001, help="learning rate")
    p.add_argument(
        "--wd", type=float, default=0.0005, help="weight decay of learning rate"
    )
    p.add_argument(
        "--train_ratio", type=float, default=0.5, help="ratio of training data"
    )
    p.add_argument(
        "--valid_ratio", type=float, default=0.25, help="ratio of validation data"
    )
    p.add_argument("--epochs", type=int, default=100, help="number of epochs to train")
    p.add_argument(
        "--num_exps", type=int, default=2, help="number of repeated experiments"
    )
    p.add_argument("--cuda", type=int, default=0, help="cuda id to use")
    p.add_argument("--seed", type=int, default=42, help="seed for randomness")
    p.add_argument(
        "--early_stopping",
        type=bool,
        default=True,
        help="early stopping after convergence",
    )
    p.add_argument(
        "--combine",
        type=str,
        default="concat",
        help="the combine operation in T-MPHN (e.g., concat, sum))",
    )
    p.add_argument(
        "--M", type=int, default=5, help="the maximum cardinality of the hypergraph"
    )
    p.add_argument(
        "--Mlst",
        type=list,
        default=[3],
        help="the maximum cardinality of the hypergraph at each layer, max(Mlst) = M",
    )
    # p.add_argument('-f') # for jupyter default
    return p.parse_args()


@dataclass
class Params:
    """
    Hyperparameter configuration for TensorHyperGNN models.

    Parameters
    ----------
    data_type : str, default="new"

    dataset : str
        Name of the dataset. Examples:
        - coauthorship: "cora", "dblp"
        - cocitation: "cora", "citeseer", "pubmed"
        - 3dObject: "ModelNet40", "NTU"
        - new: "House", "Walmart"

    model : {"T-Spectral", "T-Spatial", "T-MPHN"}
        Tensor HyperGNN model variant.

    hyperG_norm : bool, default=False
        Whether to normalize the hypergraph adjacency tensor.

    self_loop : bool, default=False
        Whether to add self-loops to the hypergraph.

    num_layers : int, default=1
        Number of HyperGNN layers.

    hid_dim : int, default=256
        Hidden-layer embedding dimension. Recommended: [64, 128, 256, 512]

    dropout : float, default=0.3
        Dropout probability applied after each HyperGNN layer.

    layernorm : bool, default=True
        Whether to apply layer normalization.

    batchnorm : bool, default=True
        Whether to apply batch normalization.

    lr : float, default=0.001
        Learning rate more sensitive since tensor operations amplifies gradients. Recommended: [0.01...0.001]
        - low lr: stable training, slower convergence, better when M is high or using deeper models
        - high lr: faster convergence, risk of divergence due to large tensor multiplication, and over generalize poorly.

    wd : float, default=5e-4
        Weight decay coefficient used in outer products and tensor multiplications which can blow up weights. Recommended: [0.005...0.0005]
        - low wd: weights grow large and modely may memorize high-order interactions
        - high wd: strong regularization and dampens high-order interactions with more stable training.

    train_ratio : float, default=0.5
        Fraction of data used for training.

    valid_ratio : float, default=0.25
        Fraction of data used for validation.

    epochs : int, default=100
        Number of training epochs.

    num_exps : int, default=2
        Number of repeated experiments.

    cuda : int, default=0
        CUDA device ID.

    seed : int, default=42
        Random seed.

    early_stopping : bool, default=True
        Whether to enable early stopping based on validation performance.

    combine : str, default="concat"
        Combination operation used in all methods when merging multiple hyperedge messages.
        Options include: "concat", "sum".
        - concat: preserves all information from each hyperedge which increase feature dimensions
        - sum: aggregates messages in lower dimension

    M : int, default=5
        defines the order of the hypergraph tensor which is the max size of any hyperedge. The model uses an M-th order adjacency tensor.
        - low M (2, 3) results in pairwise or small-group interactions: 1) faster trainig 2) better generalization for small datasets 3) may underfit if dataset has large hyperedges
        - high M (4+) results in richer joint interactions across many nodes. 1) higher expressive power 2) ideal for datasets with large hyperedges 3) computational cost grows rapidly 4) risk of overfitting 5) higher memory usage 6) training unstable if features are noisy

    Mlst : List[int], default=[3]
        defines the effects Mused at each layer of model with given method, allowing different layers to use ranging values of M to capture different representations.
        - Must satisfy: max(Mlst) == M.
        - Recommended to set orders in descending order to prevent oversmoothing. 
    """

    dataset: str
    method: Literal["T-Spectral", "T-Spatial", "T-MPHN"]
    hyperG_norm: bool = False
    data_type: str = "new"
    self_loop: bool = False
    num_layers: int = 1
    hid_dim: int = 256
    dropout: float = 0.3
    layernorm: bool = True
    batchnorm: bool = True
    lr: float = 0.001
    wd: float = 5e-4
    train_ratio: float = 0.5
    valid_ratio: float = 0.25
    epochs: int = 100
    num_exps: int = 2
    cuda: int = 0
    seed: int = 42
    seed_weights: int = 41
    seed_splits: int = 43
    early_stopping: bool = True
    combine: str = "concat"
    M: int = 5
    Mlst: List[int] = field(default_factory=lambda: [3])

@dataclass
class TTV: 
    train: Any
    test: Any
    val: Any

@dataclass
class TrainResults:
    epoch: int
    model: torch.nn.Module
    method: str
    duration: float
    loss: TTV
    accuracy: TTV
    f1: TTV
    M: int 


