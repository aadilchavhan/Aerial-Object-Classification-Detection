# Project: Aerial Object Classification & Detection (Bird vs Drone). Deadline 4 Dec 2026.
## Rules (always follow)
1. I give you ONE small step at a time. Do ONLY that step. When done, STOP and report in 3-5 lines. Never start the next step on your own.
2. Use ONLY C:\aerial-v2\venv\Scripts\python.exe. Never plain python/pip.
3. Never run two background jobs at once. Never poll in a loop. Do not train anything unless the step says so.
4. Never read large files in full (logs: tail -n 30; never cat requirements.txt). Keep output short.
5. Never say "done" without showing the file path or number that proves it. A file existing is not proof.
6. If a step needs a decision or fails twice, stop and ask me.
7. Write every completed step as 2-3 lines in PROGRESS.md.
8. Write all code yourself (docstrings, simple comments, beginner-friendly: I must explain it in a viva). Do not copy GitHub repos.
9. Models must contain their own preprocessing using serializable layers (no Lambda). The app and predict.py feed raw 0-255 RGB resized to 224x224 and nothing else.
10. Never tune on the test set. Use valid for selection. Never commit venv, datasets or files over 90 MB.
11. Every generated notebook must pass compile() on all code cells before commit.
12. Script organization: src/ = reusable modules imported by app/tests; tests/ = pytest unit/integration tests; scratch/ = one-off scripts NOT imported elsewhere (deleted after use). Never import from scratch/ in production code.
