"""Central configuration for FraudShield AI."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


@dataclass
class PipelineConfig:
    """Configuration for data simulation, feature engineering, model training, and scoring."""

    random_seed: int = 42
    n_accounts: int = 600
    n_merchants: int = 120
    n_transactions: int = 18000
    fraud_ratio: float = 0.045
    unseen_fraud_types: List[str] = field(
        default_factory=lambda: ["unseen_crypto_drain", "unseen_coordinated_micro_burst"]
    )
    test_size: float = 0.25

    # Ensemble fusion weights (supervised ML + unsupervised anomaly + Graph ML)
    weight_ml: float = 0.45
    weight_anomaly: float = 0.25
    weight_graph: float = 0.30

    # Risk tier thresholds
    threshold_medium: float = 0.35
    threshold_high: float = 0.65
    threshold_critical: float = 0.85

    # Deep Learning hyperparameters
    ae_epochs: int = 25
    ae_batch_size: int = 256
    ae_lr: float = 1e-3
    gnn_epochs: int = 45
    gnn_hidden_dim: int = 32
    gnn_lr: float = 5e-3


CATEGORICAL_COLUMNS = [
    "channel",
    "merchant_category",
    "country",
    "currency",
]

REQUIRED_INPUT_COLUMNS = [
    "transaction_id",
    "timestamp",
    "account_id",
    "merchant_id",
    "device_id",
    "ip_address",
    "amount",
    "channel",
    "merchant_category",
    "country",
]
