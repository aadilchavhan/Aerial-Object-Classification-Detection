"""
STEP 8b: Test script for Streamlit app.
Tests:
1. Headless streamlit run for 5 seconds (health check)
2. Import test for streamlit_app module
"""
import subprocess
import time
import sys
from pathlib import Path
import requests


def test_import():
    """Test that streamlit_app can be imported without errors."""
    print("Testing streamlit_app import...")
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import streamlit_app
        print("[OK] streamlit_app imports successfully")
        return True
    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        return False


def test_headless_health():
    """Start streamlit in headless mode and check health endpoint."""
    print("Testing headless Streamlit health check...")

    # Start streamlit
    env = {
        **__import__('os').environ,
        'STREAMLIT_SERVER_HEADLESS': 'true',
        'STREAMLIT_SERVER_PORT': '8502',
        'STREAMLIT_SERVER_ENABLE_CORS': 'false',
        'STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION': 'false',
    }

    proc = subprocess.Popen([
        sys.executable, '-m', 'streamlit', 'run', 'streamlit_app.py',
        '--server.headless=true',
        '--server.port=8502',
        '--server.enableCORS=false',
        '--server.enableXsrfProtection=false'
    ], cwd=Path(__file__).parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        # Wait for startup
        time.sleep(5)

        # Check health endpoint
        try:
            resp = requests.get('http://localhost:8502/_stcore/health', timeout=5)
            if resp.status_code == 200 and resp.text.strip() == 'ok':
                print("[OK] Health check passed (status: ok)")
                success = True
            else:
                print(f"[FAIL] Health check failed: status={resp.status_code}, body={resp.text}")
                success = False
        except Exception as e:
            print(f"[FAIL] Health check request failed: {e}")
            success = False

    finally:
        # Kill the process
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    return success


def main():
    print("=" * 50)
    print("STEP 8b: Streamlit App Tests")
    print("=" * 50)

    all_passed = True

    # Test 1: Import
    if not test_import():
        all_passed = False

    print()

    # Test 2: Headless health check
    if not test_headless_health():
        all_passed = False

    print()
    print("=" * 50)
    if all_passed:
        print("[OK] ALL TESTS PASSED")
        return 0
    else:
        print("[FAIL] SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())