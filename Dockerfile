FROM python:3.13-slim

# Blender as a Python module needs a few X/GL libraries even when rendering headless on the CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git ca-certificates libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 \
        libsm6 libice6 libgl1 libegl1 libgomp1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir bpy==5.3.1 numpy pillow fastapi uvicorn

# CMU Graphics Lab motion capture (free for commercial use), only the subjects the move library uses
RUN git clone --depth 1 --filter=blob:none --sparse https://github.com/meshula/cmu-mocap /opt/cmu-mocap \
    && cd /opt/cmu-mocap && git sparse-checkout set data/077 data/079 data/081 data/082 data/127 data/135 data/139 data/142 \
    && rm -rf /opt/cmu-mocap/.git

WORKDIR /app
COPY previz /app/previz
COPY deploy /app/deploy
ARG PREVIZ_VERSION=dev
ENV PREVIZ_MOCAP=/opt/cmu-mocap/data \
    PREVIZ_MOVES_CACHE=/app/moves.json \
    PREVIZ_DATA=/data \
    PYTHONUNBUFFERED=1 \
    PREVIZ_VERSION=$PREVIZ_VERSION
RUN python -c "from previz.library import catalog; catalog('/app/moves.json')"

EXPOSE 8790
HEALTHCHECK --interval=60s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8790/health')"
CMD ["uvicorn", "previz.server:app", "--host", "0.0.0.0", "--port", "8790"]
