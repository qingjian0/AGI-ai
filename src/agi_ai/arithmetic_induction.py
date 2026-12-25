"""A tiny arithmetic induction demo built from half of the 1-to-19 table.

Only table examples are stored as observed facts. Commutativity and
distributive decomposition are explicit reasoning rules; addition and
subtraction use successor/predecessor transitions. This is a symbolic
experiment, not a learned neural model.
"""

from __future__ import annotations

from dataclasses import dataclass


def _natural(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class ProductDerivation:
    """A verifiable tree for a product query."""

    left: int
    right: int
    value: int
    rule: str
    children: tuple[ProductDerivation, ...] = ()


@dataclass(frozen=True, slots=True)
class CountTrace:
    """A sequence of integer states produced by successor or predecessor."""

    operation: str
    start: int
    amount: int
    states: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DivisionResult:
    quotient: int
    remainder: int
    product_proof: ProductDerivation


class ArithmeticLearner:
    """Store multiplication examples and apply explicit arithmetic rules."""

    def __init__(self, max_factor: int = 19) -> None:
        self.max_factor = _natural(max_factor, "max_factor")
        if self.max_factor < 1:
            raise ValueError("max_factor must be at least 1")
        self._products: dict[tuple[int, int], int] = {}

    @classmethod
    def from_half_table(cls, max_factor: int = 19) -> ArithmeticLearner:
        """Load only rows where left <= right from a multiplication table."""

        learner = cls(max_factor)
        for left in range(1, max_factor + 1):
            for right in range(left, max_factor + 1):
                learner.observe_product(left, right, left * right)
        return learner

    @property
    def observed_examples(self) -> int:
        return len(self._products)

    @property
    def ordered_table_coverage(self) -> int:
        """Count ordered in-range queries answerable through commutativity."""

        return sum(
            (min(left, right), max(left, right)) in self._products
            for left in range(1, self.max_factor + 1)
            for right in range(1, self.max_factor + 1)
        )

    def observe_product(self, left: int, right: int, value: int) -> None:
        """Store one labeled example in canonical (left <= right) form."""

        left = _natural(left, "left")
        right = _natural(right, "right")
        value = _natural(value, "value")
        if not 1 <= left <= right <= self.max_factor:
            raise ValueError("observed pair must satisfy 1 <= left <= right <= max_factor")
        pair = (left, right)
        if pair in self._products and self._products[pair] != value:
            raise ValueError(f"conflicting label for product {pair}")
        self._products[pair] = value

    def multiply(self, left: int, right: int) -> ProductDerivation:
        """Answer a non-negative product using examples and explicit rules."""

        return self._multiply(_natural(left, "left"), _natural(right, "right"))

    def _multiply(self, left: int, right: int) -> ProductDerivation:
        if left == 0 or right == 0:
            return ProductDerivation(left, right, 0, "zero")

        larger, smaller = max(left, right), min(left, right)
        if larger <= self.max_factor:
            pair = (smaller, larger)
            try:
                value = self._products[pair]
            except KeyError as error:
                raise ValueError(f"no observed table example for {pair}") from error
            return ProductDerivation(left, right, value, "table_and_commutativity")

        first = self._multiply(self.max_factor, smaller)
        second = self._multiply(larger - self.max_factor, smaller)
        return ProductDerivation(
            left,
            right,
            first.value + second.value,
            "distributive_decomposition",
            (first, second),
        )

    @staticmethod
    def add(left: int, right: int) -> CountTrace:
        """Add non-negative integers by repeated successor transitions."""

        left = _natural(left, "left")
        right = _natural(right, "right")
        states = [left]
        for _ in range(right):
            states.append(states[-1] + 1)
        return CountTrace("successor", left, right, tuple(states))

    @staticmethod
    def subtract(left: int, right: int) -> CountTrace:
        """Subtract using repeated predecessor; reject negative results."""

        left = _natural(left, "left")
        right = _natural(right, "right")
        if right > left:
            raise ValueError("this demo only represents non-negative results")
        states = [left]
        for _ in range(right):
            states.append(states[-1] - 1)
        return CountTrace("predecessor", left, right, tuple(states))

    def divide(self, dividend: int, divisor: int) -> DivisionResult:
        """Find quotient and remainder by inverting the learned product rule."""

        dividend = _natural(dividend, "dividend")
        divisor = _natural(divisor, "divisor")
        if divisor == 0:
            raise ValueError("divisor must be positive")

        quotient = 0
        while self.multiply(quotient + 1, divisor).value <= dividend:
            quotient += 1
        proof = self.multiply(quotient, divisor)
        return DivisionResult(quotient, dividend - proof.value, proof)


def format_product_proof(proof: ProductDerivation, depth: int = 0) -> tuple[str, ...]:
    """Render a proof tree for people; the solver itself uses structured data."""

    indent = "  " * depth
    if proof.rule == "zero":
        return (f"{indent}{proof.left} × {proof.right} = 0 (zero rule)",)
    if proof.rule == "table_and_commutativity":
        return (
            (
                f"{indent}{proof.left} × {proof.right} = {proof.value} "
                "(observed table fact, using commutativity if needed)"
            ),
        )

    first, second = proof.children
    lines = [
        (
            f"{indent}{proof.left} × {proof.right} = "
            f"{first.value} + {second.value} (distributive decomposition)"
        )
    ]
    lines.extend(format_product_proof(first, depth + 1))
    lines.extend(format_product_proof(second, depth + 1))
    return tuple(lines)
