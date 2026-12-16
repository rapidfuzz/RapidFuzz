FROM python:3.13

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -o Acquire::Retries=5 \
    && apt-get install -y --no-install-recommends --fix-missing -o Acquire::Retries=5 gdb \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src
RUN git submodule update --init extern/rapidfuzz-cpp

ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN python -m venv /opt/venv \
    && pip install --no-cache-dir cmake ninja "scikit-build-core>=0.11" hatch-fancy-pypi-readme "Cython>=3.1.6,<3.4.0" \
                   pytest hypothesis numpy pandas scipy

ENV RAPIDFUZZ_BUILD_EXTENSION=1
RUN pip install --no-cache-dir --no-build-isolation -v -e . -Cbuild-dir=/src/build -Ceditable.rebuild=true

RUN python -c "from rapidfuzz import fuzz, process; from rapidfuzz.distance import Levenshtein; print(fuzz.ratio('a', 'b'), Levenshtein.distance('abc', 'abd'))" \
    && (pytest tests/test_utils.py -q || echo "WARNING: smoke test failed")
