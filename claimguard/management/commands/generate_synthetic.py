"""
Generate synthetic labelled claims for training ClaimGuard.

Creates a mix of legitimate and deliberately fraudulent claims so the
Isolation Forest has enough positive/negative examples beyond the 24
real Tanzania demo claims.
"""

import random
from datetime import timedelta

from claim.models import Claim
from django.core.management.base import BaseCommand
from django.utils import timezone
from insuree.models import Insuree


def generate_training_fraud(template: Claim, insuree: Insuree, index: int, today):
    """Generate a training fraud claim record with training-only fraud patterns."""
    base_amount = float(template.claimed or 1000)
    claimed = base_amount * random.uniform(4.0, 7.5)

    # Training fraud is mostly late submission with inflated totals and
    # repeated codes for the same insuree in a compact window.
    date_from = today - timedelta(days=random.randint(30, 120))
    date_claimed = date_from + timedelta(days=random.randint(45, 150))

    if index % 7 == 0:
        code = f"SYN-TRAIN-DUP-{index % 5:02d}"
    else:
        code = f"SYN-TRAIN-FRAUD-{index:04d}"

    return {
        "code": code,
        "claimed": claimed,
        "date_from": date_from,
        "date_to": date_from,
        "date_claimed": date_claimed,
    }


def generate_test_fraud(template: Claim, insuree: Insuree, index: int, today):
    """Generate a held-out test fraud claim record with test-only fraud patterns."""
    base_amount = float(template.claimed or 1000)

    # Test fraud uses a different inflation range and different implausible
    # service-code signaling than the training generator.
    if random.random() < 0.5:
        claimed = base_amount * random.uniform(10.0, 16.0)
    else:
        claimed = max(500, base_amount * random.uniform(1.8, 3.2))

    date_from = today - timedelta(days=random.randint(10, 90))
    date_claimed = date_from + timedelta(days=random.randint(0, 28))

    if index % 8 == 0:
        code = f"SYN-TEST-DUP-{index % 4:02d}"
    elif index % 5 == 0:
        code = f"SYN-TEST-IMPL-{index:04d}"
    else:
        code = f"SYN-TEST-FRAUD-{index:04d}"

    return {
        "code": code,
        "claimed": claimed,
        "date_from": date_from,
        "date_to": date_from,
        "date_claimed": date_claimed,
    }


class Command(BaseCommand):
    help = "Generate synthetic claims with fraud labels for ClaimGuard ML training."

    def add_arguments(self, parser):
        parser.add_argument(
            "--count",
            type=int,
            default=100,
            help="Number of synthetic claims to create (default 100).",
        )
        parser.add_argument(
            "--fraud-ratio",
            type=float,
            default=0.25,
            help="Fraction of claims that should look fraudulent (default 0.25).",
        )
        parser.add_argument(
            "--dataset",
            choices=["train", "test"],
            default="train",
            help="Choose whether to generate training or held-out test fraud examples.",
        )

    def handle(self, *args, **options):
        count = options["count"]
        fraud_ratio = options["fraud_ratio"]
        dataset = options["dataset"]
        insurees = list(Insuree.objects.filter(validity_to__isnull=True)[:50])
        template = (
            Claim.objects.filter(
                validity_to__isnull=True,
                health_facility__isnull=False,
                icd__isnull=False,
            )
            .select_related("health_facility", "icd")
            .first()
        )

        if not insurees:
            self.stderr.write("No insurees found — load demo data first.")
            return

        if not template:
            self.stderr.write(
                "No existing claim with health_facility and icd — load demo data first."
            )
            return

        created = 0
        today = timezone.now().date()

        for i in range(count):
            is_fraud = random.random() < fraud_ratio
            insuree = random.choice(insurees)

            if is_fraud:
                if dataset == "train":
                    fraud_meta = generate_training_fraud(template, insuree, i, today)
                else:
                    fraud_meta = generate_test_fraud(template, insuree, i, today)
                claimed = fraud_meta["claimed"]
                date_from = fraud_meta["date_from"]
                date_claimed = fraud_meta["date_claimed"]
                code = fraud_meta["code"]
            else:
                date_from = today - timedelta(days=random.randint(1, 180))
                claimed = random.uniform(500, 15000)
                date_claimed = date_from + timedelta(days=random.randint(0, 14))
                code = f"SYN-LEGIT-{i:04d}"

            Claim.objects.create(
                insuree=insuree,
                health_facility=template.health_facility,
                icd=template.icd,
                code=code,
                date_from=date_from,
                date_to=date_from,
                date_claimed=date_claimed,
                status=2,
                claimed=claimed,
                audit_user_id=template.audit_user_id or 1,
            )
            created += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"Created {created} synthetic claims "
                f"(~{int(count * fraud_ratio)} fraudulent) for {dataset} dataset."
            )
        )
