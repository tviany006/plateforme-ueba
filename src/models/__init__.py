"""Public model implementations used by the reproducible benchmarks."""

from src.models.autoencoder import AutoencoderModel
from src.models.classical_classifiers import (
    LogisticRegressionModel,
    RandomForestModel,
    SVMModel,
    XGBoostModel,
)
from src.models.deep_classifiers import GRUClassifier, LSTMClassifier, MLPModel
from src.models.isolation_forest import IsolationForestModel
from src.models.kmeans_peer_group import KMeansPeerGroupModel  # noqa: F401  (benchmark historique, ré-exporté)
from src.models.lof import LOFModel
from src.models.one_class_svm import OneClassSVMModel

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegressionModel,
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
    "svm": SVMModel,
    "isolation_forest": IsolationForestModel,
    "one_class_svm": OneClassSVMModel,
    "lof": LOFModel,
    "mlp": MLPModel,
    "lstm": LSTMClassifier,
    "gru": GRUClassifier,
    "autoencoder": AutoencoderModel,
}
