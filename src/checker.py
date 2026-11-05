"""Compare a model's final answer to the gold answer."""


def is_correct(predicted: str, gold: str, answer_type: str) -> bool:
    """Return whether `predicted` matches `gold`.

    `answer_type` is the dataset field: "numeric", "expression" or "multiple_choice".
    """
    raise NotImplementedError
