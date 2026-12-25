"""Demonstrate arithmetic rules composed from half of the 9x9 table."""

from __future__ import annotations

from agi_ai.arithmetic_induction import ArithmeticLearner, format_product_proof


def format_count(states: tuple[int, ...]) -> str:
    return " -> ".join(map(str, states))


def main() -> None:
    learner = ArithmeticLearner.from_half_table(9)
    print(
        f"Observed multiplication facts: {learner.observed_examples}/81 "
        f"(one triangular half)"
    )
    print(
        "Ordered in-table queries answerable with commutativity: "
        f"{learner.ordered_table_coverage}/81"
    )

    product = learner.multiply(17, 3)
    print("\nComposed multiplication: 17 × 3")
    for line in format_product_proof(product):
        print(line)
    print(f"result: {product.value}")

    addition = learner.add(8, 7)
    print(f"\nAddition by successor: {format_count(addition.states)}")

    subtraction = learner.subtract(addition.states[-1], 7)
    print(f"Subtraction by predecessor: {format_count(subtraction.states)}")

    division = learner.divide(50, 3)
    print(
        "\nDivision by inverting multiplication: "
        f"50 ÷ 3 = {division.quotient} remainder {division.remainder}"
    )
    print(f"check: 3 × {division.quotient} + {division.remainder} = 50")


if __name__ == "__main__":
    main()
