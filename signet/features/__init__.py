"""The network's fixed feature pipeline: clip -> face, hands and pose features.

Heavy (MediaPipe, OpenCV, PyAV, torch). Validators run it once per round over
the round's clips; miners run it over their training videos. Same code, same
pinned files, same numbers.
"""
