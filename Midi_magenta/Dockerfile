FROM python:3.9-slim

# Isolated Python 3.9 environment for Magenta on Linux (container)
# This avoids touching the host Python and its environments.

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libasound2-dev \
        libsndfile1 \
        git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel

# Preinstall a compatible NumPy and SciPy for TF wheels
RUN pip install numpy==1.26.4 scipy==1.10.1

# Core libs for MIDI processing
RUN pip install pretty_midi mido music21

# TensorFlow CPU build (avoid GPU complexity in container)
RUN pip install tensorflow==2.12.1

# Resolve common compatibility issues for Magenta/note-seq
# - protobuf pinned <4 to avoid runtime errors
# - absl-py <2 to match older Magenta releases
RUN pip install "protobuf==3.20.3" "absl-py<2" "grpcio<2"

# Core ML/audio libs pinned to versions compatible with TF 2.12 / NumPy 1.26
RUN pip install "tensorflow-probability==0.20.0" "tf-slim==1.1.0" \
    "librosa==0.10.2.post1" "matplotlib<3.9" "mir_eval==0.7" "pillow<11" "six<2"

# Magenta + note-seq
# Install note-seq first, then install Magenta without pulling its deps again
RUN pip install note-seq==0.0.5
RUN pip install --no-deps magenta==2.1.0

WORKDIR /workspace


