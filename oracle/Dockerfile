# Image for the reference-output generator: the pinned NVIDIA PyTorch image plus the pinned,
# hash-checked packages in requirements.txt. Built with network access; the generation run
# itself uses none. `pip check` also lists two base-image complaints that are not ours (a missing
# pytest, and `datasets` wanting huggingface-hub < 2, a package the oracle never imports), so
# only the complaints about the packages installed here are checked (those lines start with
# the package's name).
ARG BASE=nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
FROM ${BASE}
ARG BASE
ENV TORCLM_ORACLE_BASE_IMAGE=${BASE}
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.txt \
 && ! pip check | grep -E '^(transformers|huggingface-hub|typer|hf-xet|shellingham|annotated-doc|tokenizers|kernels|httpx2|httpcore2|tomlkit|truststore) '
WORKDIR /oracle
COPY generate.py prompts.json long_prompts.py rope_table.py /oracle/
