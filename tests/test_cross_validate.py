import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cross_validate import folds  # noqa: E402


def test_each_signer_tested_once_and_never_leaks():
    signers = list("ABCDE")
    result = folds(signers)
    assert [test for test, _, _ in result] == signers
    for test, val, train in result:
        assert test != val and test not in train and val not in train
        assert sorted([test, val, *train]) == signers
