"""
Train the ClaimGuard ML ensemble on existing claims.

Usage:
    python manage.py train_model
    python manage.py train_model --limit 500
"""

import numpy as np
from claim.models import Claim
from claimguard.scoring.features import extract_features, features_to_vector
from claimguard.scoring.model import (
    MODEL_VERSION,
    save_model,
    train_isolation_forest,
    train_supervised_classifier,
)
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Train the ClaimGuard ML ensemble on existing claims."

    def add_arguments(self, parser):
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Max claims to use (0 = all submitted claims).",
        )
        parser.add_argument(
            "--contamination",
            type=float,
            default=0.1,
            help="Expected fraud proportion for Isolation Forest.",
        )

    def handle(self, *args, **options):
        qs = Claim.objects.filter(status__gte=2, validity_to__isnull=True)
        if options["limit"]:
            qs = qs[: options["limit"]]

        claims = list(qs)
        if len(claims) < 10:
            self.stderr.write(
                f"Only {len(claims)} claims available — run generate_synthetic first."
            )
            return

        matrix = []
        labels = []
        for claim in claims:
            if claim.code and claim.code.startswith("SYN-TEST"):
                continue

            features = extract_features(claim)
            matrix.append(features_to_vector(features))
            if claim.code and (claim.code.startswith("SYN-TRAIN-FRAUD") or claim.code.startswith("SYN-TRAIN-DUP")):
                labels.append(1)
            else:
                labels.append(0)

        if len(matrix) < 10:
            self.stderr.write(
                "Not enough labeled claims available for supervised training. "
                "Generate training synthetic claims and retry."
            )
            return

        X = np.array(matrix)
        y = np.array(labels)
        unique_labels = np.unique(y)
        if len(unique_labels) < 2:
            self.stderr.write(
                "Training data must contain both fraud and legitimate examples. "
                "Generate synthetic training fraud claims first."
            )
            return

        if_model = train_isolation_forest(X, contamination=options["contamination"])
        supervised_model = train_supervised_classifier(X, y)

        model_bundle = {
            "if_model": if_model,
            "supervised_model": supervised_model,
            "version": MODEL_VERSION,
        }
        path = save_model(model_bundle)

        self.stdout.write(
            self.style.SUCCESS(
                f"Trained ensemble on {len(X)} labeled claims "
                f"→ {path}"
            )
        )
