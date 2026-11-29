"""
Test Streamlit app headless using streamlit.testing.v1.AppTest - more thorough test.
"""
import sys

# Check if streamlit.testing.v1 is available
try:
    from streamlit.testing.v1 import AppTest
    HAS_APP_TEST = True
except ImportError:
    HAS_APP_TEST = False

if HAS_APP_TEST:
    print("Using streamlit.testing.v1.AppTest")
    at = AppTest.from_file("app/streamlit_app.py")
    at.run(timeout=60)

    # Check for exceptions
    if at.exception:
        print(f"Exception: {at.exception}")
    else:
        print("✓ Initial run: No exceptions")

    # Find the radio button (mode selector) and set to Detection
    radio_elements = at.get("st.radio")
    if radio_elements:
        radio = radio_elements[0]
        print(f"Radio options: {radio.options}")
        radio.set_value("Detection")
        at.run(timeout=60)

        if at.exception:
            print(f"Exception after switching to Detection: {at.exception}")
        else:
            print("✓ Switched to Detection mode successfully")

            # Find the confidence slider
            slider_elements = at.get("st.slider")
            if slider_elements:
                slider = slider_elements[0]
                print(f"Slider value: {slider.value}")
                slider.set_value(0.5)
                at.run(timeout=60)
                if at.exception:
                    print(f"Exception after changing slider: {at.exception}")
                else:
                    print("✓ Changed confidence slider successfully")

            # Try to click a sample image button
            button_elements = at.get("st.button")
            for btn in button_elements:
                if "Several Birds" in btn.label or "Use Several Birds" in btn.label:
                    print(f"Clicking button: {btn.label}")
                    btn.click()
                    at.run(timeout=60)
                    if at.exception:
                        print(f"Exception after clicking sample: {at.exception}")
                    else:
                        print("✓ Clicked sample image button successfully")
                    break
    else:
        print("No radio button found")

    print("AppTest completed")
else:
    print("streamlit.testing.v1 not available")
    print("Running fallback server test...")
    import subprocess
    import time
    import requests

    proc = subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
        "--server.headless", "true", "--server.port", "8599",
        "--server.address", "localhost"
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    time.sleep(20)

    try:
        response = requests.get("http://localhost:8599/_stcore/health", timeout=5)
        print(f"Health check: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Health check failed: {e}")

    proc.terminate()
    try:
        stdout, stderr = proc.communicate(timeout=5)
        print("STDERR (last 3000 chars):")
        print(stderr.decode()[-3000:] if stderr else "None")
    except:
        pass