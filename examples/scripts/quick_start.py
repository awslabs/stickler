"""
Quick Start Example for StructuredObjectEvaluator

This example demonstrates the core functionality of the stickler library:
1. Comparing individual structured objects
2. Comparing sets/lists of objects (the main strength!)
3. Understanding evaluation metrics

Usage:
    python quick_start.py
"""

from typing import List

import stickler
from stickler import ComparableField, LevenshteinComparator, StructuredModel


# Step 1: Define your data structures
class Product(StructuredModel):
    """Product model for demonstration."""

    name: str = ComparableField(
        comparator=LevenshteinComparator(),
        threshold=0.7,
        weight=2.0,  # Name is important
    )

    price: float = ComparableField(
        threshold=0.95,  # Very strict for prices
        weight=1.5,
    )

    category: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )


class Order(StructuredModel):
    """Order containing multiple products."""

    order_id: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.9, weight=2.0
    )

    customer: str = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.8, weight=1.0
    )

    # This is where the magic happens - list comparison!
    products: List[Product] = ComparableField(
        weight=3.0  # Most important field
    )


def demo_individual_comparison():
    """Demonstrate comparing individual objects."""
    print("🔍 INDIVIDUAL OBJECT COMPARISON")
    print("=" * 50)

    # Create two similar products
    gt_product = Product(name="Wireless Mouse", price=25.99, category="Electronics")

    pred_product = Product(
        name="Wireless Mouse",  # Exact match
        price=25.95,  # Close but not exact
        category="Electronics",  # Exact match
    )

    print(
        f"Ground Truth: {gt_product.name} | ${gt_product.price} | {gt_product.category}"
    )
    print(
        f"Prediction:   {pred_product.name} | ${pred_product.price} | {pred_product.category}"
    )

    # Compare them
    result = stickler.evaluate(gt_product, pred_product)

    print("\n📊 Results:")
    print(f"  Overall Score: {result.overall_score:.3f}")

    print("\n📋 Field Scores:")
    for field, score in result.field_scores.items():
        print(f"  {field:10}: {score:.3f}")

    return result.overall_score


def demo_list_comparison():
    """Demonstrate the real power - comparing lists of objects."""
    print("\n🚀 LIST COMPARISON - THE REAL POWER!")
    print("=" * 50)

    # Ground truth order
    gt_order = Order(
        order_id="ORD-2024-001",
        customer="John Smith",
        products=[
            Product(name="Wireless Mouse", price=25.99, category="Electronics"),
            Product(name="USB Cable", price=12.99, category="Electronics"),
            Product(name="Notebook", price=8.50, category="Office Supplies"),
        ],
    )

    # Prediction with some differences
    pred_order = Order(
        order_id="ORD-2024-001",  # Perfect match
        customer="John Smith",  # Perfect match
        products=[
            Product(
                name="Wireless Mouse", price=25.99, category="Electronics"
            ),  # Perfect match
            Product(
                name="USB Cord", price=12.99, category="Electronics"
            ),  # Name variation
            Product(
                name="Legal Pad", price=9.99, category="Office Supplies"
            ),  # Different product
        ],
    )

    print("Ground Truth Order:")
    print(f"  ID: {gt_order.order_id} | Customer: {gt_order.customer}")
    print("  Products:")
    for i, p in enumerate(gt_order.products, 1):
        print(f"    {i}. {p.name} | ${p.price} | {p.category}")

    print("\nPredicted Order:")
    print(f"  ID: {pred_order.order_id} | Customer: {pred_order.customer}")
    print("  Products:")
    for i, p in enumerate(pred_order.products, 1):
        print(f"    {i}. {p.name} | ${p.price} | {p.category}")

    # Compare the orders
    result = stickler.evaluate(gt_order, pred_order)

    print("\n📊 Comparison Results:")
    print(f"  Overall Score: {result.overall_score:.3f}")

    print("\n📋 Field Scores:")
    for field, score in result.field_scores.items():
        print(f"  {field:10}: {score:.3f}")

    # Counts for the products list: how many items were matched, wrong or missed
    products = result["products"]

    print("\n🎯 Products List Analysis:")
    print(f"  True Positives:  {products.overall.tp} (correct matches)")
    print(f"  False Positives: {products.overall.fp} (incorrect/extra)")
    print(f"  False Negatives: {products.overall.fn} (missed)")

    print("\n📈 List Metrics:")
    print(f"  Precision: {products.precision:.3f}")
    print(f"  Recall:    {products.recall:.3f}")
    print(f"  F1 Score:  {products.f1:.3f}")

    return result.overall_score


def demo_what_failed():
    """Show what failed and why."""
    print("\n📈 WHAT FAILED AND WHY")
    print("=" * 50)

    # Simple case for clear demonstration
    gt_order = Order(
        order_id="ORD-123",
        customer="Alice Johnson",
        products=[
            Product(name="Laptop", price=999.99, category="Electronics"),
            Product(name="Mouse", price=29.99, category="Electronics"),
        ],
    )

    pred_order = Order(
        order_id="ORD-123",
        customer="Alice Johnson",
        products=[
            Product(
                name="Laptop Computer", price=999.99, category="Electronics"
            ),  # Name variation
            Product(
                name="Wireless Mouse", price=29.99, category="Electronics"
            ),  # Name variation
        ],
    )

    print("Evaluating similar but not identical orders...")

    result = stickler.evaluate(gt_order, pred_order)

    # The whole report: verdict, failures, every field
    print()
    print(result)

    # The same failures as rows, for use in code
    print("\n📋 Failures:")
    for row in result.failures:
        print(f"  {row.expected_key}: {row.reason}")


def main():
    """Run all demonstrations."""
    print("🚀 STICKLER LIBRARY QUICK START")
    print("=" * 50)
    print("Demonstrating structured object comparison & evaluation")
    print("=" * 50)

    # Demo 1: Individual object comparison
    demo_individual_comparison()

    # Demo 2: List comparison (the main strength)
    demo_list_comparison()

    # Demo 3: What failed and why
    demo_what_failed()

    # Summary
    print("\n🎯 SUMMARY")
    print("=" * 50)
    print("✅ Individual object comparison works great!")
    print("✅ List comparison uses Hungarian algorithm for optimal matching")
    print("✅ Get detailed metrics: precision, recall, F1, confusion matrices")
    print("✅ Configure thresholds and weights per field")

    print("\n🚀 Perfect Use Cases:")
    print("  • Document extraction evaluation (invoices, forms, receipts)")
    print("  • OCR quality assessment")
    print("  • Entity extraction validation")
    print("  • ML model output evaluation")
    print("  • Structured data quality measurement")

    print("\n📚 Next Steps:")
    print("  1. Try with your own data structures")
    print("  2. Experiment with different comparators and thresholds")
    print("  3. Run the non_match_analysis_demo.py for debugging")
    print("  4. Check out the Jupyter notebook for interactive examples")

    print("\n✨ Key Insight:")
    print("  The Hungarian algorithm matching in list comparison is what")
    print("  makes this library special - it finds optimal pairings even")
    print("  when objects are in different orders or partially missing!")


if __name__ == "__main__":
    main()
