"""
Non-Match Analysis for Error Debugging

This example shows how to find out what a model got wrong. It evaluates one
order with stickler.evaluate(), then reads the report, each failure and the
errors by type.

Usage:
    python non_match_analysis_demo.py
"""

from typing import List

import stickler
from stickler import (
    ComparableField,
    LevenshteinComparator,
    NumericComparator,
    StructuredModel,
)


# Define our data structures
class Product(StructuredModel):
    """Product model for demonstration."""

    name: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.7, weight=2.0
    )

    price: float = ComparableField(
        comparator=NumericComparator(),  # Prices must be equal
        threshold=0.9,
        weight=1.5,
    )

    category: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )


class Order(StructuredModel):
    """Order model containing a list of products."""

    order_id: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.9, weight=2.0
    )

    customer: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )

    products: List[Product] = ComparableField(
        weight=3.0  # Most important field
    )

    returns: List[Product] = ComparableField(weight=1.0)


def create_sample_data():
    """Create sample ground truth and prediction data."""
    print("📋 Creating Sample Data")
    print("=" * 50)

    # Ground Truth Order
    gt_products = [
        Product(name="Wireless Mouse", price=25.99, category="Electronics"),
        Product(name="USB Cable", price=12.99, category="Electronics"),
        Product(name="Notebook", price=8.50, category="Office Supplies"),
        Product(name="Coffee Mug", price=15.99, category="Kitchenware"),
    ]

    gt_order = Order(
        order_id="ORD-2024-001",
        customer="John Smith",
        products=gt_products,
        returns=[],
    )

    print("Ground Truth Order:")
    print(f"  Order ID: {gt_order.order_id}")
    print(f"  Customer: {gt_order.customer}")
    print("  Products:")
    for i, product in enumerate(gt_order.products):
        print(f"    {i}: {product.name} - ${product.price} - {product.category}")

    # Prediction with various types of mismatches
    pred_products = [
        Product(
            name="Wireless Mouse", price=25.99, category="Electronics"
        ),  # Perfect match
        Product(
            name="USB Cord", price=12.99, category="Electronics"
        ),  # Name mismatch (FD)
        Product(
            name="Legal Pad", price=9.99, category="Office Supplies"
        ),  # Different product (FD)
        # The Coffee Mug is missing (FN)
    ]

    pred_order = Order(
        order_id="ORD-2024-001",
        customer="John Smith",
        products=pred_products,
        returns=[
            Product(name="Water Bottle", price=18.50, category="Drinkware")
        ],  # Nothing was returned (FA)
    )

    print("\nPredicted Order:")
    print(f"  Order ID: {pred_order.order_id}")
    print(f"  Customer: {pred_order.customer}")
    print("  Products:")
    for i, product in enumerate(pred_order.products):
        print(f"    {i}: {product.name} - ${product.price} - {product.category}")

    return gt_order, pred_order


def show_the_report(result):
    """print(result) gives the verdict, what failed and every field."""
    print("\n🔍 The Report")
    print("=" * 50)
    print(result)


def show_each_failure(result):
    """Each failure holds the two values, where they are, and why they differ."""
    print("\n🔧 Each Failure")
    print("=" * 50)

    for row in result.failures:
        print(f"\n{row.expected_key}: {row.reason}")
        print(f"  expected: {describe(row.expected_value)}")
        print(f"  got:      {describe(row.actual_value)}")


def describe(value):
    """A product on one line; anything else as it is."""
    if isinstance(value, dict):
        return f"{value['name']} - ${value['price']} - {value['category']}"
    return value


def show_errors_by_type(result):
    """The counts say what kind of error each field has."""
    print("\n🎯 Errors by Type")
    print("=" * 50)

    for path in ("order_id", "customer", "products", "returns"):
        counts = result[path].overall
        print(f"  {path:10} wrong={counts.fd} missing={counts.fn} extra={counts.fa}")

    print("\n  wrong:   a value was paired but scored below its threshold (FD)")
    print("  missing: a ground truth value has no prediction (FN)")
    print("  extra:   a prediction has no ground truth value (FA)")


def main():
    """Run the non-match analysis demo."""
    print("🚀 Non-Match Analysis for Error Debugging")
    print("=" * 60)

    gt_order, pred_order = create_sample_data()
    result = stickler.evaluate(gt_order, pred_order)

    show_the_report(result)
    show_each_failure(result)
    show_errors_by_type(result)

    print("\n📚 Next Steps:")
    print("1. Start with the fields that have the most errors")
    print("2. Compare 'expected' and 'got' to see what the model did")
    print(
        "3. If a value should have matched, adjust the field's comparator or threshold"
    )


if __name__ == "__main__":
    main()
