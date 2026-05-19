"""
Bug Condition Exploration Test for Aviation Pipeline Column Fix

**Validates: Requirements 1.1, 1.2, 2.1, 2.3**

CRITICAL: This test MUST FAIL on unfixed code - failure confirms the bug exists.
DO NOT attempt to fix the test or the code when it fails.

This test encodes the expected behavior - it will validate the fix when it passes after implementation.

GOAL: Surface counterexamples that demonstrate the bug exists.

The test verifies that clean_chunk() correctly extracts sensor columns when input contains
English title case column names (e.g., "Inlet pressure", "Control port pressure").
"""

import pandas as pd
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck
import sys
import os

# Add scripts directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from utils import clean_chunk

# Expected sensor columns in standardized format
EXPECTED_SENSOR_COLS = [
    'inlet_pressure',
    'control_port_pressure',
    'drain_pressure',
    'output_pressure',
    'x_vibration',
    'y_vibration',
    'z_vibration',
    'output_flow',
    'drain_flow',
    'speed',
    'torque'
]

# English column names as they appear in actual CSV files
ENGLISH_COLUMN_NAMES = [
    'Inlet pressure',
    'Control port pressure',
    'Drain pressure',
    'Output pressure',
    'X vibration',
    'Y vibration',
    'Z vibration',
    'Output flow',
    'Drain flow',
    'Speed',
    'Torque'
]


def create_csv_chunk_with_english_columns(num_rows=100):
    """
    Create a synthetic CSV chunk with English title case column names
    that mimics the structure of actual CSV files (healthy1.csv, etc.)
    
    This represents the bug condition: CSV with English column names.
    """
    data = {}
    
    # Add Time columns (duplicates - one per sensor)
    for i in range(len(ENGLISH_COLUMN_NAMES)):
        data[f'Time'] = [i * 0.01 for i in range(num_rows)]
    
    # Add sensor columns with English names
    for col_name in ENGLISH_COLUMN_NAMES:
        # Generate realistic sensor values
        if 'pressure' in col_name.lower():
            data[col_name] = [0.5 + i * 0.01 for i in range(num_rows)]
        elif 'vibration' in col_name.lower():
            data[col_name] = [5.0 + i * 0.01 for i in range(num_rows)]
        elif 'flow' in col_name.lower():
            data[col_name] = [800.0 + i * 0.5 for i in range(num_rows)]
        elif col_name == 'Speed':
            data[col_name] = [2000.0 + i * 0.1 for i in range(num_rows)]
        elif col_name == 'Torque':
            data[col_name] = [10.0 + i * 0.01 for i in range(num_rows)]
    
    return pd.DataFrame(data)


@given(num_rows=st.integers(min_value=10, max_value=200))
@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_bug_condition_english_columns_extracted(num_rows):
    """
    Property 1: Bug Condition - English Column Names Not Extracted
    
    **Validates: Requirements 1.1, 1.2, 2.1, 2.3**
    
    CRITICAL: This test MUST FAIL on unfixed code - failure confirms the bug exists.
    
    Scoped PBT Approach: Scope the property to CSV chunks with English title case 
    column names (e.g., "Inlet pressure", "Control port pressure").
    
    Test that clean_chunk() correctly extracts sensor columns when input contains 
    English title case column names.
    
    The test assertions verify that output contains all expected sensor columns:
    inlet_pressure, control_port_pressure, drain_pressure, output_pressure, 
    x_vibration, y_vibration, z_vibration, output_flow, drain_flow, speed, torque
    
    EXPECTED OUTCOME: Test FAILS (this is correct - it proves the bug exists)
    
    Expected counterexamples: output DataFrames contain only "fault" column 
    with no sensor measurement columns.
    """
    # Create a chunk with English column names (bug condition)
    chunk = create_csv_chunk_with_english_columns(num_rows)
    
    # Use a test filepath that will be recognized as "healthy"
    test_filepath = "data/raw/healthy1.csv"
    
    # Process the chunk through clean_chunk (UNFIXED code)
    result = clean_chunk(chunk, test_filepath)
    
    # ASSERTIONS: These will FAIL on unfixed code, proving the bug exists
    
    # Assert 1: Result should have rows (not be empty after processing)
    assert len(result) > 0, f"Result is empty! Expected {num_rows} rows after cleaning."
    
    # Assert 2: Result should contain the fault column
    assert 'fault' in result.columns, "Result missing 'fault' column"
    
    # Assert 3: Result should contain ALL expected sensor columns
    # THIS IS THE KEY ASSERTION THAT WILL FAIL ON UNFIXED CODE
    missing_cols = [col for col in EXPECTED_SENSOR_COLS if col not in result.columns]
    assert len(missing_cols) == 0, (
        f"COUNTEREXAMPLE FOUND: Missing sensor columns: {missing_cols}. "
        f"Result only contains: {list(result.columns)}. "
        f"This confirms the bug: English column names are not being extracted!"
    )
    
    # Assert 4: Result should have the correct number of columns (11 sensors + 1 fault)
    expected_col_count = len(EXPECTED_SENSOR_COLS) + 1  # +1 for fault
    assert len(result.columns) == expected_col_count, (
        f"Expected {expected_col_count} columns (11 sensors + fault), "
        f"but got {len(result.columns)}: {list(result.columns)}"
    )
    
    # Assert 5: All sensor columns should have numeric dtype
    for col in EXPECTED_SENSOR_COLS:
        if col in result.columns:
            assert pd.api.types.is_numeric_dtype(result[col]), (
                f"Column {col} should be numeric but has dtype {result[col].dtype}"
            )


def test_bug_condition_with_actual_csv_data():
    """
    Test with actual CSV data from healthy1.csv to demonstrate the bug.
    
    **Validates: Requirements 1.1, 1.2, 2.1, 2.3**
    
    This test loads a real chunk from the actual CSV file and verifies that
    all sensor columns are extracted correctly.
    
    EXPECTED OUTCOME: Test FAILS on unfixed code (proves bug exists)
    """
    # Load a small chunk from the actual CSV file
    csv_path = "data/raw/healthy1.csv"
    chunk = pd.read_csv(csv_path, nrows=100)
    
    # Process through clean_chunk (UNFIXED code)
    result = clean_chunk(chunk, csv_path)
    
    # ASSERTIONS: These will FAIL on unfixed code
    
    print(f"\nActual CSV columns: {list(chunk.columns)}")
    print(f"Result columns after clean_chunk: {list(result.columns)}")
    print(f"Result shape: {result.shape}")
    
    # Assert: Result should contain all expected sensor columns
    missing_cols = [col for col in EXPECTED_SENSOR_COLS if col not in result.columns]
    assert len(missing_cols) == 0, (
        f"COUNTEREXAMPLE: Actual CSV processing failed! "
        f"Missing columns: {missing_cols}. "
        f"Result only has: {list(result.columns)}. "
        f"Input had columns: {list(chunk.columns)}"
    )
    
    # Assert: Result should have 12 columns (11 sensors + fault)
    assert len(result.columns) == 12, (
        f"Expected 12 columns but got {len(result.columns)}: {list(result.columns)}"
    )
    
    # Assert: Result should have rows
    assert len(result) > 0, "Result is empty after processing!"


if __name__ == "__main__":
    # Run the tests
    print("=" * 80)
    print("BUG CONDITION EXPLORATION TEST")
    print("=" * 80)
    print("\nCRITICAL: These tests are EXPECTED TO FAIL on unfixed code.")
    print("Failure confirms the bug exists.\n")
    
    pytest.main([__file__, "-v", "-s"])
