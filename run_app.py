"""
Start the CoinSense Streamlit app on the Jetson.

    python run_app.py

Why not just "streamlit run app.py"? On the Jetson, PyTorch crashes (segmentation fault)
when CUDA is started for the first time from one of Streamlit's background threads.
This script starts CUDA in the main thread first, then launches Streamlit.
"""
import os
import sys

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

if torch.cuda.is_available():
    torch.zeros(1, device="cuda")          # start CUDA in the main thread
    print("GPU ready:", torch.cuda.get_device_name(0))
else:
    print("No GPU found - running on CPU")

import cv2  # noqa: E402,F401
import ultralytics  # noqa: E402,F401
from streamlit.web import cli  # noqa: E402

sys.argv = ["streamlit", "run", "app.py",
            "--server.address", "0.0.0.0", "--server.port", "8501",
            "--server.fileWatcherType", "none"] + sys.argv[1:]
sys.exit(cli.main())
