# The network's execution runtime.
#
# This image belongs to the subnet, not to any miner. Validators pull it by the
# digest pinned in `constants.RUNTIME_PROFILES`, mount a submission's model at
# /model read-only, mount `signet/validator/run_model.py` at /signet, and run
# that. A submission contributes weights and a loader class; it never builds,
# publishes or influences an image.
#
# Two properties are contract requirements, not style:
#
#   1. Everything a model may need at run time is baked in. Containers run with
#      `--network none`, so anything fetched at run time is an R07 rejection —
#      including the MediaPipe bundle below, which a pose pipeline would
#      otherwise download on first use.
#   2. No entrypoint of our own. The validator names the program, so nothing
#      here can decide what runs.
#
# Changing the contents of this image changes what every submission executes in,
# so a rebuild is a network upgrade: build, push, and pin the new digest in
# RUNTIME_PROFILES under a new profile name. Use the `Publish runtime` workflow
# rather than building by hand — see docs/operations/runtime-release.md.
#
#   docker build -f docker/runtime/Dockerfile -t <registry>/signet-runtime:<profile> .

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# Links the published package to this repository, which is not cosmetic: it is
# how a validator gets from an image digest to the Dockerfile and the licence
# terms that produced it, and how the package inherits the repository's
# visibility instead of defaulting to private and being unpullable.
LABEL org.opencontainers.image.source="https://github.com/Signtech-Lab/signet-subnet" \
      org.opencontainers.image.description="Signet network runtime. Validators mount a submission read-only and drive it with their own runner; miners neither build nor publish this." \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.documentation="https://github.com/Signtech-Lab/signet-subnet/blob/main/docs/validator.md"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip libgl1 libglib2.0-0 libgles2 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY docker/runtime/requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# The MediaPipe Holistic bundle, baked in and pinned by digest. Fetched at build
# time precisely because it cannot be fetched at run time. It is the runtime's,
# offered to every submission, and is not charged against any miner; a keypoint
# estimator a miner ships in their own repository is.
ADD https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task \
    /app/models/holistic_landmarker.task
# ADD from a URL writes the file 0600 owned by root, and the sandbox runs as the
# validator's unprivileged uid: without this every clip fails to open it.
RUN echo "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8  /app/models/holistic_landmarker.task" | sha256sum -c - \
    && chmod -R a+rX /app
ENV SIGNET_HOLISTIC_MODEL=/app/models/holistic_landmarker.task

# The subnet package, so a model can import the pose contract and the shared
# reference extractor instead of vendoring its own copy.
COPY signet /app/signet
ENV PYTHONPATH=/app

# Deliberately no ENTRYPOINT: the validator supplies the program it runs.
