import pytest

from agi_ai.arithmetic_induction import ArithmeticLearner


def test_half_table_has_45_examples_and_covers_all_ordered_pairs() -> None:
    learner = ArithmeticLearner.from_half_table(9)

    assert learner.observed_examples == 45
    assert learner.ordered_table_coverage == 81
    assert learner.multiply(3, 8).value == 24


def test_composes_out_of_table_product_with_distributivity() -> None:
    learner = ArithmeticLearner.from_half_table(9)

    proof = learner.multiply(17, 3)

    assert proof.value == 51
    assert proof.rule == "distributive_decomposition"
    assert [child.value for child in proof.children] == [27, 24]


def test_addition_and_subtraction_are_state_transitions() -> None:
    learner = ArithmeticLearner.from_half_table()

    addition = learner.add(8, 7)
    subtraction = learner.subtract(addition.states[-1], 7)

    assert addition.states == tuple(range(8, 16))
    assert subtraction.states == tuple(range(15, 7, -1))


@pytest.mark.parametrize(
    ("dividend", "divisor", "quotient", "remainder"),
    [(51, 3, 17, 0), (50, 3, 16, 2)],
)
def test_division_inverts_multiplication(
    dividend: int, divisor: int, quotient: int, remainder: int
) -> None:
    learner = ArithmeticLearner.from_half_table(9)

    result = learner.divide(dividend, divisor)

    assert (result.quotient, result.remainder) == (quotient, remainder)
    assert divisor * result.quotient + result.remainder == dividend


def test_rejects_zero_divisor_and_negative_subtraction_result() -> None:
    learner = ArithmeticLearner.from_half_table()

    with pytest.raises(ValueError, match="positive"):
        learner.divide(10, 0)
    with pytest.raises(ValueError, match="non-negative"):
        learner.subtract(3, 4)


def test_incomplete_observed_table_does_not_fabricate_a_base_fact() -> None:
    learner = ArithmeticLearner(3)
    learner.observe_product(1, 1, 1)

    with pytest.raises(ValueError, match="no observed table example"):
        learner.multiply(2, 2)
