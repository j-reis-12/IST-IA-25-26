import pytest
import subprocess
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "slitherlink.py"

def load_test_case(test_num) -> tuple[str, str]:
    """
    Load test input and expected output from files.
    
    Parameters:
        test_num: Test case number (1-9)
    
    Returns:
        Tuple with (test_input, expected_output)
    """
    test_file = Path(__file__).resolve().parent / f"test{test_num:02d}.txt"
    out_file = Path(__file__).resolve().parent / f"test{test_num:02d}.out"
    
    with test_file.open('r', encoding='utf-8') as f:
        test_input = f.read().strip()
    with out_file.open('r', encoding='utf-8') as f:
        expected_output = f.read().strip()
    
    return test_input, expected_output

def run_main(test_input) -> str:
    """Run the main function of slitherlink.py with the given test input and
    capture the output."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH)],
        input=test_input,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=SCRIPT_PATH.parent,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"slitherlink.py exited with {result.returncode}\
                \nstderr:\n{result.stderr}"
        )
    return result.stdout.strip()

class TestSlitherlink:
    """Test suite for Slitherlink puzzle solver"""
    
    def test_case_01(self):
        test_input, expected = load_test_case(1)
        result = run_main(test_input)
        assert result == expected

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
