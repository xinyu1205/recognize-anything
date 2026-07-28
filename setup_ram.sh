#!/bin/bash
# Set up RAM+ in an isolated venv.
#
# recognize-anything vendors a copy of transformers' BertModel from v4.15
# (see ram/models/bert.py) instead of importing it live, so it broke as
# transformers moved internal APIs around. The vendored code has been
# patched in this checkout (ram/models/bert.py, ram/models/utils.py) to
# work with current transformers (validated against 5.14.1) — no version
# pin is needed anymore.
set -e

VENV=".venv-ram"
WEIGHTS_DIR="models/ram_plus"
WEIGHTS_FILE="$WEIGHTS_DIR/ram_plus_swin_large_14m.pth"

# ---------------------------------------------------------------------------
# 1. Create venv
# ---------------------------------------------------------------------------
if [ ! -d "$VENV" ]; then
    echo "Creating $VENV …"
    uv venv "$VENV" --python 3.11
else
    echo "$VENV already exists"
fi

PIP="$VENV/bin/pip"

# ---------------------------------------------------------------------------
# 2. Install PyTorch (reuse system CUDA version if available)
# ---------------------------------------------------------------------------
if ! "$VENV/bin/python" -c "import torch" 2>/dev/null; then
    echo "Installing PyTorch …"
    CUDA_VER=$(python3 -c "import torch; print('cu' + torch.version.cuda.replace('.',''))" 2>/dev/null || echo "cpu")
    if [ "$CUDA_VER" = "cpu" ]; then
        uv pip install --python "$VENV/bin/python" torch torchvision
    else
        uv pip install --python "$VENV/bin/python" torch torchvision \
            --index-url "https://download.pytorch.org/whl/$CUDA_VER"
    fi
fi

# ---------------------------------------------------------------------------
# 3. Install recognize-anything deps (latest transformers, no pin) + this
#    checkout's patched ram package in editable mode
# ---------------------------------------------------------------------------
if ! "$VENV/bin/python" -c "import ram" 2>/dev/null; then
    echo "Installing recognize-anything deps with latest transformers …"
    uv pip install --python "$VENV/bin/python" \
        transformers timm pillow scipy fairscale
    uv pip install --python "$VENV/bin/python" -e .
fi

# ---------------------------------------------------------------------------
# 4. Install Streamlit in the RAM venv
# ---------------------------------------------------------------------------
if ! "$VENV/bin/python" -c "import streamlit" 2>/dev/null; then
    echo "Installing streamlit …"
    uv pip install --python "$VENV/bin/python" streamlit
fi

# ---------------------------------------------------------------------------
# 5. Download weights
# ---------------------------------------------------------------------------
mkdir -p "$WEIGHTS_DIR"
if [ ! -f "$WEIGHTS_FILE" ]; then
    echo "Downloading RAM+ weights (~3 GB) …"
    "$VENV/bin/python" -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id='ma7583/ramplus',
    filename='ram_plus_swin_large_14m.pth',
    local_dir='$WEIGHTS_DIR',
)
print('Downloaded to:', path)
"
else
    echo "Weights already present at $WEIGHTS_FILE"
fi

echo ""
echo "Setup complete. Run inference with:"
echo "  $VENV/bin/python inference_ram_plus.py --image images/demo/demo1.jpg --pretrained $WEIGHTS_FILE"
