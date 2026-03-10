# tests/test_stage0.py
import os
import sys


def test_directories():
    required = [
        'data/raw', 'data/processed', 'data/held_out',
        'descriptors', 'surrogate/models', 'agent',
        'optimizer', 'evaluation', 'logs', 'docs',
        'paper', 'figures', 'tests'
    ]
    for d in required:
        assert os.path.isdir(d), f"FAIL: directory missing: {d}"
    print("PASS: all directories exist")


def test_raw_data_files():
    required = [
        'data/raw/hea_cleaned_5677.csv',
        'data/raw/elemental_propertieses.csv',
        'data/raw/Enthalpy_mix.csv'
    ]
    for f in required:
        assert os.path.isfile(f), f"FAIL: file missing: {f}"
    print("PASS: all raw data files present")


def test_environment():
    try:
        import pymatgen.core as mg
        import xgboost
        import sklearn
        import skopt
        print("PASS: core imports successful")
    except ImportError as e:
        raise AssertionError(f"FAIL: import error: {e}")


def test_env_template():
    assert os.path.isfile('.env.template'), "FAIL: .env.template missing"
    print("PASS: .env.template exists")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    test_directories()
    test_raw_data_files()
    test_environment()
    test_env_template()
    print("\nSTAGE 0 GO/NO-GO: PASS — ready for Stage 1")
