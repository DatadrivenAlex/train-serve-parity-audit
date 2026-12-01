import pytest

from parity_audit import audit


def test_identical_features_pass():
    result = audit([{"age": 40.0, "income": None}], [{"age": 40.0, "income": None}])
    assert result.passed and result.checked == 1

def test_reports_value_unit_mismatch():
    result = audit([{"temperature": 20.0}], [{"temperature": 68.0}])
    assert result.mismatches[0].reason == "value_mismatch"

def test_reports_missing_key_separately_from_null():
    result = audit([{"x": None}], [{}])
    assert result.mismatches[0].reason == "missing_feature"

def test_reports_null_mismatch():
    assert audit([{"x": None}], [{"x": 0.0}]).mismatches[0].reason == "null_mismatch"

def test_small_floating_point_rounding_is_tolerated():
    assert audit([{"x": 1.0}], [{"x": 1.00000001}]).passed

def test_row_count_mismatch_is_rejected():
    with pytest.raises(ValueError): audit([{}], [])

def test_negative_tolerance_is_rejected():
    with pytest.raises(ValueError): audit([{}], [{}], abs_tol=-1)
