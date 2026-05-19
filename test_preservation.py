"""
Preservation Property Tests for Aviation Pipeline Column Fix

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5**

CRITICAL: These tests MUST PASS on unfixed code - passing confirms baseline behavior to preserve.

These tests verify that non-column-mapping behaviors (fault detection, numeric conversion,
data cleaning, chunk processing, output format) remain unchanged after the fix is implemented.

GOAL: Capture existing behavior that must be preserved after the fix.

Property 2: Preservation - Non-Column-Mapping Behavior Preserved
"""

import pandas as pd
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck, assume
import sys
import os
import tempfile
import sqlite3

# Add scripts directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from utils import clean_chunk, detect_fault, FILE_FAULT_MAP, SENSOR_COLS


# ============================================================================
# Property 2.1: Fault Detection Preservation
# ============================================================================

@given(
    fault_type=st.sampled_from(['healthy', 'bearbush', 'piston_wear', 'valve_wear']),
    file_number=st.integers(min_value=1, max_value=10)
)
@settings(max_examples=50)
def test_preservation_fault_detection(fault_type, file_number):
    """
    Property 2.1: Fault Detection Preservation
    
    **Validates: Requirements 3.1**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that fault detection from filenames works correctly for all file types.
    The fault detection logic should assign correct labels:
    - healthy → "Healthy"
    - bearbush → "Bear Bush Wear"
    - piston_wear → "Piston Wear"
    - valve_wear → "Valve Wear"
    
    This behavior must be preserved after the fix.
    """
    # Create test filepath
    test_filepath = f"data/raw/{fault_type}{file_number}.csv"
    
    # Test detect_fault function directly
    detected_fault = detect_fault(test_filepath)
    
    # Expected fault label
    expected_fault = FILE_FAULT_MAP[fault_type]
    
    # Assert: Fault detection should work correctly
    assert detected_fault == expected_fault, (
        f"Fault detection failed for {test_filepath}. "
        f"Expected '{expected_fault}', got '{detected_fault}'"
    )


@given(
    fault_type=st.sampled_from(['healthy', 'bearbush', 'piston_wear', 'valve_wear']),
    num_rows=st.integers(min_value=10, max_value=100)
)
@settings(max_examples=50)
def test_preservation_fault_label_in_output(fault_type, num_rows):
    """
    Property 2.1b: Fault Label in Output DataFrame
    
    **Validates: Requirements 3.1**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that the fault label is correctly added to the output DataFrame
    by clean_chunk() for all fault types.
    """
    # Create a simple DataFrame with Chinese column names (to avoid bug condition)
    # This ensures we're testing fault detection, not column mapping
    data = {
        '供油压力PT2_MPa': [0.5 + i * 0.01 for i in range(num_rows)],
        '控制口压力PT3_MPa': [0.6 + i * 0.01 for i in range(num_rows)],
    }
    chunk = pd.DataFrame(data)
    
    # Create test filepath
    test_filepath = f"data/raw/{fault_type}1.csv"
    
    # Process through clean_chunk
    result = clean_chunk(chunk, test_filepath)
    
    # Expected fault label
    expected_fault = FILE_FAULT_MAP[fault_type]
    
    # Assert: Result should contain fault column
    assert 'fault' in result.columns, "Result missing 'fault' column"
    
    # Assert: All rows should have the correct fault label
    assert (result['fault'] == expected_fault).all(), (
        f"Fault label incorrect. Expected all rows to have '{expected_fault}', "
        f"but got: {result['fault'].unique()}"
    )


# ============================================================================
# Property 2.2: Numeric Conversion Preservation
# ============================================================================

@given(
    num_rows=st.integers(min_value=10, max_value=100),
    invalid_ratio=st.floats(min_value=0.0, max_value=0.3)
)
@settings(max_examples=50)
def test_preservation_numeric_conversion_with_errors(num_rows, invalid_ratio):
    """
    Property 2.2: Numeric Conversion with Error Handling
    
    **Validates: Requirements 3.3**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that pd.to_numeric with errors='coerce' works correctly.
    Invalid values should be converted to NaN, not raise errors.
    
    This behavior must be preserved after the fix.
    """
    # Create DataFrame with Chinese column names (to avoid bug condition)
    # Include some invalid values that should be coerced to NaN
    num_invalid = int(num_rows * invalid_ratio)
    
    data = {
        '供油压力PT2_MPa': [0.5 + i * 0.01 for i in range(num_rows - num_invalid)] + 
                          ['invalid'] * num_invalid,
        '控制口压力PT3_MPa': [0.6 + i * 0.01 for i in range(num_rows - num_invalid)] + 
                            ['N/A'] * num_invalid,
    }
    chunk = pd.DataFrame(data)
    
    test_filepath = "data/raw/healthy1.csv"
    
    # Process through clean_chunk
    result = clean_chunk(chunk, test_filepath)
    
    # Assert: Result should have numeric dtypes for sensor columns
    for col in result.columns:
        if col != 'fault':  # Skip fault column (it's a string)
            assert pd.api.types.is_numeric_dtype(result[col]), (
                f"Column {col} should be numeric but has dtype {result[col].dtype}"
            )
    
    # Assert: Invalid values should have been dropped by dropna()
    # So result should have fewer rows than input
    assert len(result) <= num_rows, (
        f"Result has more rows ({len(result)}) than input ({num_rows})"
    )
    
    # Assert: Result should not contain any NaN values (they should be dropped)
    assert not result.isnull().any().any(), (
        f"Result contains NaN values, but dropna() should have removed them"
    )


# ============================================================================
# Property 2.3: Data Cleaning Preservation (dropna)
# ============================================================================

@given(
    num_rows=st.integers(min_value=20, max_value=100),
    num_missing=st.integers(min_value=1, max_value=10)
)
@settings(max_examples=50)
def test_preservation_dropna_removes_invalid_rows(num_rows, num_missing):
    """
    Property 2.3: Data Cleaning with dropna()
    
    **Validates: Requirements 3.4**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that dropna() correctly removes rows with missing or invalid values.
    
    This behavior must be preserved after the fix.
    """
    assume(num_missing < num_rows)  # Ensure we have some valid rows
    
    # Create DataFrame with Chinese column names (to avoid bug condition)
    # Include some rows with missing values
    data = {
        '供油压力PT2_MPa': [0.5 + i * 0.01 for i in range(num_rows - num_missing)] + 
                          [None] * num_missing,
        '控制口压力PT3_MPa': [0.6 + i * 0.01 for i in range(num_rows)],
    }
    chunk = pd.DataFrame(data)
    
    test_filepath = "data/raw/healthy1.csv"
    
    # Process through clean_chunk
    result = clean_chunk(chunk, test_filepath)
    
    # Assert: Result should have no NaN values
    assert not result.isnull().any().any(), (
        f"Result contains NaN values, but dropna() should have removed them"
    )
    
    # Assert: Result should have fewer rows than input (missing rows dropped)
    assert len(result) < num_rows, (
        f"Result has {len(result)} rows, but should have fewer than {num_rows} "
        f"(missing rows should be dropped)"
    )
    
    # Assert: Result should have exactly (num_rows - num_missing) rows
    expected_rows = num_rows - num_missing
    assert len(result) == expected_rows, (
        f"Expected {expected_rows} rows after dropna, but got {len(result)}"
    )


# ============================================================================
# Property 2.4: Chunk Size Preservation
# ============================================================================

def test_preservation_chunk_size_constant():
    """
    Property 2.4: Chunk Size Preservation
    
    **Validates: Requirements 3.2**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that CHUNK_SIZE=2000 is used consistently in the pipeline.
    
    This behavior must be preserved after the fix.
    """
    # Import pipeline module to check CHUNK_SIZE
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    import pipeline
    
    # Assert: CHUNK_SIZE should be 2000
    assert pipeline.CHUNK_SIZE == 2000, (
        f"CHUNK_SIZE should be 2000, but got {pipeline.CHUNK_SIZE}"
    )


# ============================================================================
# Property 2.5: Output Format Preservation
# ============================================================================

@given(
    num_rows=st.integers(min_value=10, max_value=100)
)
@settings(max_examples=30)
def test_preservation_output_dataframe_structure(num_rows):
    """
    Property 2.5: Output DataFrame Structure
    
    **Validates: Requirements 3.5**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that the output DataFrame has the correct structure:
    - Contains 'fault' column
    - All sensor columns have numeric dtype
    - No NaN values (after dropna)
    
    This behavior must be preserved after the fix.
    """
    # Create DataFrame with Chinese column names (to avoid bug condition)
    data = {
        '供油压力PT2_MPa': [0.5 + i * 0.01 for i in range(num_rows)],
        '控制口压力PT3_MPa': [0.6 + i * 0.01 for i in range(num_rows)],
        '排油口压力PT4_MPa': [0.4 + i * 0.01 for i in range(num_rows)],
    }
    chunk = pd.DataFrame(data)
    
    test_filepath = "data/raw/healthy1.csv"
    
    # Process through clean_chunk
    result = clean_chunk(chunk, test_filepath)
    
    # Assert: Result should be a DataFrame
    assert isinstance(result, pd.DataFrame), (
        f"Result should be a DataFrame, but got {type(result)}"
    )
    
    # Assert: Result should contain 'fault' column
    assert 'fault' in result.columns, "Result missing 'fault' column"
    
    # Assert: Result should have at least one sensor column
    sensor_cols = [col for col in result.columns if col != 'fault']
    assert len(sensor_cols) > 0, "Result has no sensor columns"
    
    # Assert: All sensor columns should have numeric dtype
    for col in sensor_cols:
        assert pd.api.types.is_numeric_dtype(result[col]), (
            f"Sensor column {col} should be numeric but has dtype {result[col].dtype}"
        )
    
    # Assert: Result should have no NaN values
    assert not result.isnull().any().any(), (
        f"Result contains NaN values, but dropna() should have removed them"
    )
    
    # Assert: Result should have rows
    assert len(result) > 0, "Result is empty"


# ============================================================================
# Property 2.6: Column Filtering Preservation
# ============================================================================

@given(
    num_rows=st.integers(min_value=10, max_value=100)
)
@settings(max_examples=30)
def test_preservation_column_filtering_keeps_only_sensor_cols(num_rows):
    """
    Property 2.6: Column Filtering Preservation
    
    **Validates: Requirements 3.5**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that clean_chunk() keeps only relevant sensor columns and drops
    any extra columns that are not in SENSOR_COLS.
    
    This behavior must be preserved after the fix.
    """
    # Create DataFrame with Chinese column names (to avoid bug condition)
    # Include extra columns that should be filtered out
    data = {
        '供油压力PT2_MPa': [0.5 + i * 0.01 for i in range(num_rows)],
        '控制口压力PT3_MPa': [0.6 + i * 0.01 for i in range(num_rows)],
        'ExtraColumn1': [1.0] * num_rows,  # Should be filtered out
        'ExtraColumn2': [2.0] * num_rows,  # Should be filtered out
    }
    chunk = pd.DataFrame(data)
    
    test_filepath = "data/raw/healthy1.csv"
    
    # Process through clean_chunk
    result = clean_chunk(chunk, test_filepath)
    
    # Assert: Result should not contain extra columns
    assert 'ExtraColumn1' not in result.columns, (
        "Result contains ExtraColumn1, but it should be filtered out"
    )
    assert 'ExtraColumn2' not in result.columns, (
        "Result contains ExtraColumn2, but it should be filtered out"
    )
    
    # Assert: Result should only contain sensor columns + fault
    for col in result.columns:
        if col != 'fault':
            assert col in SENSOR_COLS, (
                f"Column {col} is not in SENSOR_COLS, but it's in the result"
            )


# ============================================================================
# Property 2.7: Fault Detection Edge Cases
# ============================================================================

@given(
    unknown_prefix=st.text(
        alphabet=st.characters(whitelist_categories=('Lu', 'Ll')),
        min_size=5,
        max_size=15
    ).filter(lambda x: x.lower() not in ['healthy', 'bearbush', 'piston_wear', 'valve_wear'])
)
@settings(max_examples=30)
def test_preservation_fault_detection_unknown_files(unknown_prefix):
    """
    Property 2.7: Fault Detection for Unknown Files
    
    **Validates: Requirements 3.1**
    
    CRITICAL: This test MUST PASS on unfixed code.
    
    Verifies that detect_fault() returns 'Unknown' for files that don't match
    any known fault type prefix.
    
    This behavior must be preserved after the fix.
    """
    # Create test filepath with unknown prefix
    test_filepath = f"data/raw/{unknown_prefix}1.csv"
    
    # Test detect_fault function
    detected_fault = detect_fault(test_filepath)
    
    # Assert: Should return 'Unknown' for unrecognized files
    assert detected_fault == 'Unknown', (
        f"Expected 'Unknown' for unrecognized file {test_filepath}, "
        f"but got '{detected_fault}'"
    )


if __name__ == "__main__":
    # Run the tests
    print("=" * 80)
    print("PRESERVATION PROPERTY TESTS")
    print("=" * 80)
    print("\nCRITICAL: These tests are EXPECTED TO PASS on unfixed code.")
    print("Passing confirms baseline behavior to preserve.\n")
    
    pytest.main([__file__, "-v", "-s"])
