"""
Test Streamlit app by running the server and making HTTP requests.
"""
import sys
import subprocess
import time
import requests

print("Starting Streamlit server...")
proc = subprocess.Popen([
    sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
    "--server.headless", "true", "--server.port", "8599",
    "--server.address", "localhost"
], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

# Wait for server to start
print("Waiting for server to start...")
time.sleep(25)

try:
    # Check health endpoint
    print("Checking health endpoint...")
    response = requests.get("http://localhost:8599/_stcore/health", timeout=10)
    print(f"Health check: {response.status_code} - {response.text}")

    # Try to access the main page
    print("Accessing main page...")
    response = requests.get("http://localhost:8599/", timeout=10)
    print(f"Main page: {response.status_code}, length={len(response.text)}")

    if "Aerial Object Classification" in response.text:
        print("✓ Page title found in response")
    if "Detection" in response.text:
        print("✓ Detection mode mentioned in response")

except Exception as e:
    print(f"Request failed: {e}")
finally:
    print("\nTerminating server...")
    proc.terminate()
    try:
        stdout, stderr = proc.communicate(timeout=5)
        print("STDERR (last 3000 chars):")
        print(stderr.decode()[-3000:] if stderr else "None")
    except:
        pass