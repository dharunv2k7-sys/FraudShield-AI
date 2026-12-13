"""CLI runner to generate dataset, train ML + Deep Learning + Graph ML models, and output evaluation report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fraudshield.pipeline import FraudShieldPipeline


def main() -> None:
    print("Training FraudShield AI (Tabular ML + Deep Autoencoder + GraphSAGE)...")
    pipeline = FraudShieldPipeline.train_and_evaluate(save_artifacts=True)
    print("\n=== FraudShield AI Evaluation Summary ===")
    print(json.dumps(pipeline.metrics_report["models"], indent=2))
    print("\n=== Zero-Day Unseen Fraud Benchmark ===")
    print(json.dumps(pipeline.metrics_report["unseen_fraud_benchmark"], indent=2))
    print("\nArtifacts saved to ./artifacts and datasets saved to ./data")


if __name__ == "__main__":
    main()
