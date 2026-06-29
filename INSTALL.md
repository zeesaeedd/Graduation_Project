# FurnishAR — Installation & Setup Guide

Welcome to **FurnishAR**, a high-performance hybrid pipeline for 3D furniture reconstruction using TripoSR with LoRA injection. 

Follow this guide to get your environment set up and the backend server running.

---

## 1. Prerequisites

Before installing the project, make sure you have the following installed on your machine:
- **Git**
- **Miniconda** or **Anaconda** (Highly recommended for managing Python environments)
- **NVIDIA GPU** with CUDA support (Minimum 8GB VRAM recommended for fast texture baking and 3D inference)

---

## 2. Environment Setup

We recommend creating a dedicated Conda environment to avoid package conflicts.

1. Open your terminal or Anaconda Prompt.
2. Create a new environment named `tripo` (you can use Python 3.9 or 3.10):
   ```bash
   conda create -n tripo python=3.10 -y
   ```
3. Activate the new environment:
   ```bash
   conda activate tripo
   ```

---

## 3. Install Dependencies

With the `tripo` environment activated, install the required PyTorch and Python packages.

### Step 1: Install PyTorch (CUDA)
For the best performance, you need the CUDA-enabled version of PyTorch. (Adjust the CUDA version below if you have a different setup, but CUDA 11.8 or 12.1 is recommended):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 2: Install Core Requirements
Install the core 3D processing and AI dependencies using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Step 3: Install Backend Server Packages
FurnishAR uses FastAPI for its high-performance backend. Install the server dependencies:
```bash
pip install fastapi uvicorn python-multipart qrcode
```

---

## 4. Running the Application

FurnishAR is split into a **Python Backend** and a **Web-based Frontend**.

### Starting the Backend Server
Make sure you are in the project's root directory and your `tripo` conda environment is activated.

```bash
conda activate tripo
python backend.py
```

Wait until you see the following message indicating the server is ready:
```text
=======================================================
  FurnishAR Backend v3 — loading models...
=======================================================
...
INFO:     Application startup complete.
```

### Accessing the Frontend
Once the backend server is running on `http://localhost:8000`:
1. Simply double-click the `FurnishAR.html` file in your file explorer to open it in your default web browser (Chrome or Edge recommended).
2. Upload a photo of a furniture piece.
3. Toggle **"Bake Texture"** on for high-quality AR meshes, or turn it off for lightning-fast previews!

---

## Troubleshooting

- **`[Errno 10048] error while attempting to bind on address`**: 
  This means port 8000 is already in use. You likely have another instance of the backend running in the background. Stop all Python terminal processes and try again.
- **`ModuleNotFoundError: No module named 'numpy'`**: 
  Make sure you have explicitly activated your conda environment (`conda activate tripo`) before running `python backend.py`.
- **Generation stuck at "Loading mesh..."**: 
  If you are running the backend in your terminal and you recently updated the Python scripts, you MUST restart the backend server (`CTRL+C`, then `python backend.py`) for the frontend to receive the new data format.
