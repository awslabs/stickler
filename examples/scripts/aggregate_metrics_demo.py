#!/usr/bin/env python3
"""
Aggregate Metrics Demo

Every result has two sets of counts:

- overall: one count per top-level field, or per item of a list
- aggregate: one count per individual value, at every depth

This script evaluates one nested record and prints both, for the document and
for each field.
"""

from typing import List, Optional

import stickler
from stickler import (
    ComparableField,
    ExactComparator,
    LevenshteinComparator,
    NumericComparator,
    StructuredModel,
)


# Define nested data models
class Contact(StructuredModel):
    phone: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=1.0
    )
    email: Optional[str] = ComparableField(
        default=None, comparator=ExactComparator(), threshold=1.0, weight=1.0
    )


class Address(StructuredModel):
    street: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )
    city: str = ComparableField(comparator=ExactComparator(), threshold=1.0, weight=1.0)
    zip_code: str = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=1.0
    )


class Pet(StructuredModel):
    match_threshold = 0.8  # Threshold for object-level matching

    pet_id: int = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=1.0
    )
    name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.85, weight=1.0
    )
    species: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.85, weight=1.0
    )
    age: Optional[int] = ComparableField(
        default=None, comparator=NumericComparator(), threshold=0.9, weight=1.0
    )


class Customer(StructuredModel):
    customer_id: int = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=1.0
    )
    name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )
    contact: Contact = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=1.0
    )
    address: Address = ComparableField(
        comparator=ExactComparator(), threshold=1.0, weight=1.0
    )
    pets: List[Pet] = ComparableField(weight=1.0)


def show(label, counts):
    """Print one set of counts and its F1."""
    print(
        f"   {label:18} TP={counts.tp} FD={counts.fd} FA={counts.fa} FN={counts.fn}"
        f"  F1={counts.f1:.3f}"
    )


def demonstrate_aggregate_feature():
    """Evaluate one customer and compare the two sets of counts."""

    print("🚀 AGGREGATE METRICS DEMO")
    print("=" * 60)

    # Ground truth data
    gt_data = {
        "customer_id": 12345,
        "name": "John Smith",
        "contact": {"phone": "555-123-4567", "email": "john@example.com"},
        "address": {"street": "123 Main St", "city": "Seattle", "zip_code": "98101"},
        "pets": [
            {"pet_id": 1001, "name": "Buddy", "species": "Dog", "age": 5},
            {"pet_id": 1002, "name": "Whiskers", "species": "Cat", "age": 3},
        ],
    }

    # Prediction with various types of errors
    pred_data = {
        "customer_id": 12345,  # ✅ TP
        "name": "Jon Smith",  # ✅ TP (close enough with Levenshtein)
        "contact": {
            "phone": "555-999-8888",  # ❌ FD (wrong phone)
            "email": "john@example.com",  # ✅ TP
        },
        "address": {
            "street": "456 Oak Ave",  # ❌ FD (wrong street)
            "city": "Seattle",  # ✅ TP
            "zip_code": "98102",  # ❌ FD (wrong zip)
        },
        "pets": [
            {
                "pet_id": 1001,  # ✅ TP
                "name": "Buddy",  # ✅ TP
                "species": "Dog",  # ✅ TP
                "age": 6,  # ❌ FD (wrong age)
            },
            {
                "pet_id": 1002,  # ✅ TP
                "name": "Whiskers",  # ✅ TP
                "species": "Cat",  # ✅ TP
                "age": 4,  # ❌ FD (wrong age)
            },
        ],
    }

    # Create model instances
    gt_customer = Customer(**gt_data)
    pred_customer = Customer(**pred_data)

    result = stickler.evaluate(gt_customer, pred_customer)

    print("\n🔍 WHOLE DOCUMENT")
    show("overall", result.overall)  # one count per top-level field or list item
    show("aggregate", result.aggregate)  # one count per value, at every depth

    print("\n📊 AGGREGATE FOR EACH FIELD")
    for path, field in result.fields.items():
        show(path, field.aggregate)

    print("\n📋 HOW TO READ THIS")
    print(
        "   'overall' judges contact as one object. 'aggregate' counts its phone and email."
    )
    print(
        "   Both pets were rejected (one wrong age puts each below match_threshold), so"
    )
    print("   each counts as one FD and the values inside them are not counted.")


if __name__ == "__main__":
    demonstrate_aggregate_feature()
