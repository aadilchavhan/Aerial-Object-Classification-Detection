"""
Test Streamlit app headless using streamlit.testing.v1.AppTest.
"""
import sys

# Check if streamlit.testing.v1 is available
try:
    from streamlit.testing.v1 import AppTest
    HAS_APP_TEST = True
except ImportError:
    HAS_APP_TEST = False


def test_streamlit_app():
    """Test Streamlit app with AppTest - just verify it runs without exceptions."""
    if not HAS_APP_TEST:
        print("streamlit.testing.v1 not available - skipping")
        return

    print("Using streamlit.testing.v1.AppTest")
    at = AppTest.from_file("../app/streamlit_app.py")
    at.run(timeout=60)

    # Check for exceptions
    if at.exception:
        print(f"Exception: {at.exception}")
        raise AssertionError(f"Streamlit app raised exception: {at.exception}")
    else:
        print("PASS: App loads without exceptions")

    print("AppTest completed - PASSED")


if __name__ == "__main__":
    test_streamlit_app()