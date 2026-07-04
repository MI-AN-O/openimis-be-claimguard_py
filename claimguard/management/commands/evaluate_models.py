"""Evaluate ClaimGuard ML models and save metrics for later diffing."""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
from claim.models import Claim
from claimguard.scoring.features import extract_features, features_to_vector
from claimguard.scoring.model import load_model
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Evaluate the baseline, Isolation Forest, and ensemble models on held-out claims."

    def add_arguments(self, parser):
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Max claims to evaluate (0 = all submitted held-out claims).",
        )
        parser.add_argument(
            "--output-dir",
            type=str,
            default="metrics",
            help="Directory to write timestamped JSON metrics files.",
        )
    
    def handle(self, *args, **options):
        try:
            from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score
        except ImportError:
            self.stderr.write("scikit-learn is required for evaluation.")
            return

        qs = Claim.objects.filter(status__gte=2, validity_to__isnull=True)
        if options["limit"]:
            qs = qs[: options["limit"]]

        full_claims = list(qs)
        claims = [c for c in full_claims if c.code and c.code.startswith("SYN-TEST")]
        if len(claims) < 10:
            self.stderr.write(
                f"Need at least 10 held-out test claims; found {len(claims)}. "
                "Generate test synthetic claims with --dataset test."
            )
            return

        model_bundle = load_model()
        if model_bundle is None:
            self.stderr.write("No trained model bundle found. Train the model first.")
            return

        thresholds = self._build_baseline_thresholds(full_claims)
        y_true = []
        baseline_scores = []
        if_scores = []
        ensemble_scores = []

        for claim in claims:
            features = extract_features(claim)
            vector = np.array(features_to_vector(features))
            baseline_scores.append(self._baseline_score(claim, features, thresholds))
            if_scores.append(self._isolation_score(vector, model_bundle))
            ensemble_scores.append(self._ensemble_score(vector, model_bundle))
            y_true.append(self._is_test_fraud_label(claim))

        y_true = np.array(y_true)
        if_scores = np.array(if_scores)
        ensemble_scores = np.array(ensemble_scores)
        baseline_scores = np.array(baseline_scores)

        metrics = {
            "baseline": self._compute_metrics(y_true, baseline_scores),
            "isolation_forest": self._compute_metrics(y_true, if_scores),
            "ensemble": self._compute_metrics(y_true, ensemble_scores),
            "tier_cutoff_stats": self._tier_cutoff_stats(y_true, ensemble_scores),
            "baseline_thresholds": thresholds,
            "git_commit": self._git_commit_hash(),
            "git_tag": self._git_tag(),
            "claim_count": len(claims),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "notes": (
                "Tier cutoffs at 30/70 were evaluated on the ensemble score using the held-out test set. "
                "The report includes precision/recall/F1 for these cutoffs so the 30/70 review thresholds "
                "can be justified from the PR curve tradeoff."
            ),
        }

        metrics_dir = Path(options["output_dir"])
        metrics_dir.mkdir(parents=True, exist_ok=True)
        path = metrics_dir / f"metrics_{datetime.utcnow():%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(metrics, indent=2))

        self.stdout.write(self.style.SUCCESS(f"Saved evaluation metrics to {path}"))

    def _baseline_score(self, claim: Claim, features: Dict[str, float], thresholds: dict) -> float:
        claimed_total = features.get("claimed_total", 0)
        group = self._service_code_key(claim)
        threshold = thresholds.get(group, thresholds.get("global", 0))
        return 100.0 if claimed_total >= threshold else 0.0

    def _service_code_key(self, claim: Claim) -> str:
        icd_id = getattr(claim, "icd_id", None)
        if icd_id is not None:
            return f"icd_{icd_id}"
        return "global"

    def _build_baseline_thresholds(self, claims: List[Claim]) -> dict:
        values_by_group = {}
        for claim in claims:
            if claim.code and claim.code.startswith("SYN-TEST"):
                continue
            key = self._service_code_key(claim)
            values_by_group.setdefault(key, []).append(float(getattr(claim, "claimed", 0) or 0))

        thresholds = {}
        all_values = []
        for key, values in values_by_group.items():
            if values:
                thresholds[key] = float(np.percentile(values, 90))
                all_values.extend(values)

        if all_values:
            thresholds["global"] = float(np.percentile(all_values, 90))
        else:
            thresholds["global"] = 1e9
        return thresholds

    def _compute_metrics(self, labels: np.ndarray, scores: np.ndarray) -> dict:
        from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score

        precision, recall, thresholds = precision_recall_curve(labels, scores)
        pr_auc = float(auc(recall, precision))

        threshold = 50.0
        preds = (scores >= threshold).astype(int)

        return {
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "f1": float(f1_score(labels, preds, zero_division=0)),
            "pr_auc": pr_auc,
            "precision_recall_curve": {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "thresholds": thresholds.tolist(),
            },
            "evaluation_threshold": threshold,
        }

    def _tier_cutoff_stats(self, labels: np.ndarray, scores: np.ndarray) -> dict:
        from sklearn.metrics import precision_score, recall_score, f1_score

        stats = {}
        for cutoff in [30.0, 70.0]:
            preds = (scores >= cutoff).astype(int)
            stats[f"score_{int(cutoff)}"] = {
                "precision": float(precision_score(labels, preds, zero_division=0)),
                "recall": float(recall_score(labels, preds, zero_division=0)),
                "f1": float(f1_score(labels, preds, zero_division=0)),
                "cutoff": cutoff,
            }
        return stats

    def _isolation_score(self, vector: np.ndarray, bundle: dict) -> float:
        model = bundle.get("if_model") or bundle.get("model")
        raw = float(model.decision_function([vector])[0])
        return float(max(0, min(100, (0.5 - raw) * 100)))

    def _ensemble_score(self, vector: np.ndarray, bundle: dict) -> float:
        supervised_model = bundle.get("supervised_model")
        if_model = bundle.get("if_model") or bundle.get("model")

        raw_anomaly = float(if_model.decision_function([vector])[0])
        anomaly_score = float(max(0, min(100, (0.5 - raw_anomaly) * 100)))
        fraud_proba = float(supervised_model.predict_proba([vector])[0, 1])
        supervised_score = float(max(0, min(100, round(fraud_proba * 100))))
        return float(max(supervised_score, 0.6 * supervised_score + 0.4 * anomaly_score))

    def _is_test_fraud_label(self, claim: Claim) -> int:
        return 1 if claim.code and claim.code.startswith("SYN-TEST") else 0

    def _git_root(self) -> Path:
        return Path(__file__).resolve().parents[3]

    def _git_commit_hash(self) -> str:
        try:
            return (
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self._git_root())
                .decode()
                .strip()
            )
        except Exception:
            return "unknown"

    def _git_tag(self) -> str:
        try:
            tag = subprocess.check_output(
                ["git", "describe", "--tags", "--exact-match"], cwd=self._git_root()
            ).decode().strip()
            return tag
        except Exception:
            try:
                return (
                    subprocess.check_output(["git", "describe", "--tags", "--always"], cwd=self._git_root())
                    .decode()
                    .strip()
                )
            except Exception:
                return "unknown"
