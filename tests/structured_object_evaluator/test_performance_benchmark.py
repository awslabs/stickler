"""Bounds on the comparison work StructuredModel does.

Each limit is the number of comparator calls one ``compare_with()`` makes today.
A change that compares anything again fails here on every machine, and one that
compares less still passes.
"""
from typing import List

from stickler.structured_object_evaluator.models.structured_model import StructuredModel


class Address(StructuredModel):
    """Address model for testing."""
    street: str
    city: str
    zip_code: str


class Contact(StructuredModel):
    """Contact model for testing."""
    name: str
    email: str
    phone: str
    address: Address


class Invoice(StructuredModel):
    """Invoice model for testing."""
    invoice_id: str
    amount: float
    contacts: List[Contact]
    items: List[str]


def test_performance_simple_comparison(comparator_calls):
    """Bound the work of a simple field comparison."""
    # Create test data
    gt = Contact(
        name="John Doe",
        email="john@example.com",
        phone="555-1234",
        address=Address(street="123 Main St", city="Boston", zip_code="02101")
    )
    pred = Contact(
        name="John Doe",
        email="john@example.com",
        phone="555-1234",
        address=Address(street="123 Main St", city="Boston", zip_code="02101")
    )
    
    gt.compare_with(pred, include_confusion_matrix=True)
    comparator_calls.assert_at_most(9, "simple comparison")


def test_performance_nested_comparison(comparator_calls):
    """Bound the work of a nested structure comparison."""
    # Create test data with nested structures
    gt = Invoice(
        invoice_id="INV-001",
        amount=1500.00,
        contacts=[
            Contact(
                name="John Doe",
                email="john@example.com",
                phone="555-1234",
                address=Address(street="123 Main St", city="Boston", zip_code="02101")
            ),
            Contact(
                name="Jane Smith",
                email="jane@example.com",
                phone="555-5678",
                address=Address(street="456 Oak Ave", city="Cambridge", zip_code="02139")
            )
        ],
        items=["Item A", "Item B", "Item C"]
    )
    
    pred = Invoice(
        invoice_id="INV-001",
        amount=1500.00,
        contacts=[
            Contact(
                name="John Doe",
                email="john@example.com",
                phone="555-1234",
                address=Address(street="123 Main St", city="Boston", zip_code="02101")
            ),
            Contact(
                name="Jane Smith",
                email="jane@example.com",
                phone="555-5678",
                address=Address(street="456 Oak Ave", city="Cambridge", zip_code="02139")
            )
        ],
        items=["Item A", "Item B", "Item C"]
    )
    
    gt.compare_with(pred, include_confusion_matrix=True, document_non_matches=True)
    comparator_calls.assert_at_most(75, "nested comparison")


def test_performance_large_list_comparison(comparator_calls):
    """Bound the work of comparing large lists."""
    # Create test data with large lists
    contacts = [
        Contact(
            name=f"Person {i}",
            email=f"person{i}@example.com",
            phone=f"555-{i:04d}",
            address=Address(street=f"{i} Main St", city="Boston", zip_code="02101")
        )
        for i in range(50)
    ]
    
    gt = Invoice(
        invoice_id="INV-LARGE",
        amount=50000.00,
        contacts=contacts,
        items=[f"Item {i}" for i in range(100)]
    )
    
    pred = Invoice(
        invoice_id="INV-LARGE",
        amount=50000.00,
        contacts=contacts[:],  # Copy
        items=[f"Item {i}" for i in range(100)]
    )
    
    # 50 contacts with nested addresses, and 100 items.
    gt.compare_with(pred, include_confusion_matrix=True)
    comparator_calls.assert_at_most(28_402, "large list comparison")
