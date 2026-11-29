FROM nvcr.io/nvidia/pytorch:25.11-py3

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements*.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/requirements-lock.txt

COPY . /workspace/phakir-frozen-backbones
RUN pip install --no-cache-dir -e /workspace/phakir-frozen-backbones

WORKDIR /workspace/phakir-frozen-backbones

# Mount points:
#   /workspace/data/organized/PhaKIR/public   PhaKIR public videos (read-only)
#   /workspace/foundation_models              backbone weights (see weights/README.md)
#   /workspace/fm_weights                     EndoViT weights
#   /workspace/phakir-frozen-backbones/outputs               run outputs
CMD ["bash"]
