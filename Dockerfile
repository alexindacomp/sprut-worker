# Worker image of Sprut. Build from the repository root (the contracts
# submodule must be checked out; src/sprut is generated from it and committed):
#
#   docker build --build-arg VERSION=1.2.3 -t sprut-worker .
#   docker run --rm --network none sprut-worker version
#   docker build --target diagnostic --build-arg VERSION=1.2.3 -t sprut-worker-diagnostic .
#
# Stages:
#   deps     installs the hashed runtime locks (requirements/runtime.txt from
#            PyPI, requirements/pytorch-cpu.txt from the PyTorch CPU index) and
#            the sources into /opt/sprut-worker/lib
#   dev      the dev/CI toolchain (requirements/dev.txt) used by scripts/dev.sh;
#            never shipped
#   hardened the base image without pip and setuid/setgid bits, with the
#            unprivileged numeric user/group 65532 "sprut"; the start of both
#            shipped images
#   diagnostic-src, diagnostic
#            the diagnostic image of the smoke test (sprut-contracts
#            docs/diagnostic-protocol.md): hardened + the standard-library
#            diagnostic program, nothing else of the worker (no locks, no
#            torch, grpc or protobuf); built only with --target diagnostic
#   runtime  the image (default target, the last stage): hardened +
#            /opt/sprut-worker/lib (root-owned, no group/other write), run as
#            the user 65532
#
# Every install is pip --require-hashes --no-deps --only-binary :all: from a
# lock written by scripts/lock.sh: no sdist builds, no compiler, no credentials.
# Each lock is installed from its own single index (--index-url, never an extra
# index): pytorch-cpu.txt (torch and torchvision CPU builds only) from
# https://download.pytorch.org/whl/cpu, every other lock from PyPI; no other
# network access at build time. The image holds no model weights (.dockerignore
# admits only the sources and the locks).

# Base pinned by digest (python:3.12.16-slim-trixie, image index); the same
# Python minor as pyproject.toml requires-python and the locks. This is the
# only FROM that names an image: every stage starts from "base" (directly or
# through "hardened"), scripts/lock.sh and the release workflow
# (.github/workflows/release.yml) read the reference from this line, and Dependabot
# (.github/dependabot.yml) updates it.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

FROM base AS deps
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
COPY requirements/runtime.txt requirements/pytorch-cpu.txt /tmp/
RUN python -m pip install --quiet --require-hashes --no-deps --only-binary :all: \
      --index-url https://pypi.org/simple --target /opt/sprut-worker/lib \
      -r /tmp/runtime.txt \
 && python -m pip install --quiet --require-hashes --no-deps --only-binary :all: \
      --index-url https://download.pytorch.org/whl/cpu --target /opt/sprut-worker/lib \
      -r /tmp/pytorch-cpu.txt \
 && find /opt/sprut-worker/lib/torch/bin -mindepth 1 -maxdepth 1 \
      ! -name torch_shm_manager -exec rm -rf {} + \
 && rm /opt/sprut-worker/lib/distutils-precedence.pth \
 && PYTHONPATH=/opt/sprut-worker/lib python -m pip check \
 && chmod -R u=rwX,go=rX /opt/sprut-worker
# Removed after the hash-checked install, nothing added: torch/bin holds
# torch's C++ test programs, a protoc and their TorchScript test fixtures
# (*.pt, *.ptl, upgrader_models), none used at runtime (torch_shm_manager is,
# by torch.multiprocessing), and the fixtures would pass for model files in the
# no-weights check. setuptools' distutils-precedence.pth is inert here (no .pth
# file of a PYTHONPATH directory is processed). pip check (the base image's pip,
# never shipped: the runtime stage uninstalls it) proves that the two locks
# together meet every requirement of every installed distribution. Modes are
# normalised (no group/other write, readable by all), for the sources below as
# well, so a loose umask or a drvfs checkout never ships writable code.
COPY src/sprut /opt/sprut-worker/lib/sprut
COPY src/sprut_worker /opt/sprut-worker/lib/sprut_worker
# VERSION is written into the package; only [0-9A-Za-z.+-] is accepted, so the
# value can never break out of the Python string literal.
ARG VERSION=0.0.0-dev
RUN case "$VERSION" in \
      ""|*[!0-9A-Za-z.+-]*) echo "invalid VERSION: $VERSION" >&2; exit 1 ;; \
    esac \
 && printf '"""Version of the worker; written by the image build."""\n\n__version__ = "%s"\n' "$VERSION" \
      > /opt/sprut-worker/lib/sprut_worker/_version.py \
 && python -m compileall -q --invalidation-mode unchecked-hash \
      /opt/sprut-worker/lib/sprut /opt/sprut-worker/lib/sprut_worker \
 && chmod -R u=rwX,go=rX /opt/sprut-worker/lib/sprut /opt/sprut-worker/lib/sprut_worker

FROM base AS dev
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
COPY requirements/dev.txt requirements/pytorch-cpu.txt /tmp/
RUN python -m venv /opt/dev \
 && /opt/dev/bin/python -m pip install --quiet --require-hashes --no-deps \
      --only-binary :all: --index-url https://pypi.org/simple -r /tmp/dev.txt \
 && /opt/dev/bin/python -m pip install --quiet --require-hashes --no-deps \
      --only-binary :all: --index-url https://download.pytorch.org/whl/cpu \
      -r /tmp/pytorch-cpu.txt
ENV PATH=/opt/dev/bin:$PATH PYTHONDONTWRITEBYTECODE=1 SPRUT_DEV_CONTAINER=1
WORKDIR /src

FROM base AS hardened
# Nothing is installed at run time: pip is uninstalled (the base image has no
# setuptools/wheel of its own; the setuptools in /opt/sprut-worker/lib is a
# locked dependency of torch), and no file keeps a setuid/setgid bit (su,
# passwd, mount, ... of the base image).
RUN python -m pip uninstall --quiet --yes pip \
 && find / -xdev -type f -perm /6000 -exec chmod ug-s {} + \
 && groupadd --gid 65532 sprut \
 && useradd --uid 65532 --gid 65532 --no-create-home --home-dir /nonexistent \
      --shell /usr/sbin/nologin --no-log-init sprut

# The diagnostic program: the package root (its __init__ imports only
# _version) and sprut_worker/diagnostic, standard library only. VERSION is
# written and the code compiled as in deps.
FROM base AS diagnostic-src
COPY src/sprut_worker/__init__.py /out/sprut_worker/__init__.py
COPY src/sprut_worker/diagnostic /out/sprut_worker/diagnostic
ARG VERSION=0.0.0-dev
RUN case "$VERSION" in \
      ""|*[!0-9A-Za-z.+-]*) echo "invalid VERSION: $VERSION" >&2; exit 1 ;; \
    esac \
 && printf '"""Version of the worker; written by the image build."""\n\n__version__ = "%s"\n' "$VERSION" \
      > /out/sprut_worker/_version.py \
 && python -m compileall -q --invalidation-mode unchecked-hash /out/sprut_worker \
 && chmod -R u=rwX,go=rX /out

# The diagnostic image (protocol version 1, sprut-contracts
# docs/diagnostic-protocol.md section 4): ENTRYPOINT python3 -I (no PYTHON*
# variable, no user site, no working directory on sys.path) -m
# sprut_worker.diagnostic, found in the interpreter's own site-packages, so it
# behaves the same whatever environment a container gets. Setting ENTRYPOINT
# clears the base image's CMD: without arguments the program exits 2. No VOLUME
# and no HEALTHCHECK (a client refuses an image with either, section 2.1).
# /sprut/state is owned by 65532:65532 with mode 0700: a new named volume
# mounted there takes this ownership (Docker's copy-up, section 3 rule 5), so
# the user can write it although the root filesystem is read-only. Labels in
# the Sprut namespace (io.github.alexindacomp.sprut.) belong to the clients
# only; the protocol label uses the repository's own prefix
# io.github.alexindacomp.sprut-worker.
FROM hardened AS diagnostic
RUN install -d -o 65532 -g 65532 -m 0700 /sprut/state
# Root-owned and read-only for the user (modes normalised in diagnostic-src).
COPY --from=diagnostic-src /out/sprut_worker /usr/local/lib/python3.12/site-packages/sprut_worker
ARG VERSION=0.0.0-dev
LABEL org.opencontainers.image.title="sprut-worker-diagnostic" \
      org.opencontainers.image.description="Sprut diagnostic image (smoke test, diagnostic protocol 1)" \
      org.opencontainers.image.source="https://github.com/alexindacomp/sprut-worker" \
      org.opencontainers.image.version="${VERSION}" \
      io.github.alexindacomp.sprut-worker.diagnostic.protocol-version="1"
USER 65532:65532
WORKDIR /
ENTRYPOINT ["/usr/local/bin/python3", "-I", "-m", "sprut_worker.diagnostic"]

FROM hardened AS runtime
# Root-owned and read-only for the worker user (modes normalised in deps).
COPY --from=deps /opt/sprut-worker/lib /opt/sprut-worker/lib
ENV PYTHONPATH=/opt/sprut-worker/lib PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ARG VERSION=0.0.0-dev
LABEL org.opencontainers.image.title="sprut-worker" \
      org.opencontainers.image.description="Sprut worker image" \
      org.opencontainers.image.source="https://github.com/alexindacomp/sprut-worker" \
      org.opencontainers.image.version="${VERSION}"
USER 65532:65532
WORKDIR /
ENTRYPOINT ["/usr/local/bin/python3", "-m", "sprut_worker"]
CMD ["version"]
