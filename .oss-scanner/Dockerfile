FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates gdb \
        python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src
RUN git submodule update --init extern/rapidfuzz-cpp

ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir "scikit-build-core>=0.11" hatch-fancy-pypi-readme "Cython>=3.1.6,<3.4.0" \
                   pytest hypothesis numpy pandas scipy

ENV RAPIDFUZZ_BUILD_EXTENSION=1
RUN pip install --no-cache-dir --no-build-isolation -v -e . -Cbuild-dir=/src/build -Ceditable.rebuild=true

RUN python -c "from rapidfuzz import fuzz, process; from rapidfuzz.distance import Levenshtein; print(fuzz.ratio('a', 'b'), Levenshtein.distance('abc', 'abd'))" \
    && (pytest tests/test_utils.py -q || echo "WARNING: smoke test failed")
