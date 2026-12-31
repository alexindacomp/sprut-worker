# Worker image of Sprut. Build from the repository root (the contracts
# submodule must be checked out; src/sprut is generated from it and committed):
#
#   docker build --build-arg VERSION=1.2.3 -t sprut-worker .
#   docker run --rm --network none sprut-worker version
#   docker build --target diagnostic --build-arg VERSION=1.2.3 -t sprut-worker-diagnostic .
#   docker build --target cuda-smoke --build-arg VERSION=1.2.3 -t sprut-worker-cuda-smoke .
#
# Stages:
#   deps     installs the hashed runtime locks (requirements/runtime.txt from
#            PyPI, requirements/pytorch-cpu.txt from the PyTorch CPU index) and
#            the sources into /opt/sprut-worker/lib
#   dev      the dev/CI toolchain (requirements/dev.txt) used by scripts/dev.sh;
#            never shipped
#   hardened the base image without pip and setuid/setgid bits, with the
#            unprivileged numeric user/group 65532 "sprut"; the start of every
#            shipped image
#   diagnostic-src, diagnostic
#            the diagnostic image of the smoke test (sprut-contracts
#            docs/diagnostic-protocol.md): hardened + the standard-library
#            diagnostic program, nothing else of the worker (no locks, no
#            torch, grpc or protobuf); built only with --target diagnostic
#   cuda-smoke-src, cuda-smoke-libs, cuda-smoke
#            the CUDA smoke image (the same document, section 7): hardened + the
#            CUDA build of torch (requirements/cuda-smoke.txt,
#            requirements/pytorch-cuda.txt) + the smoke program; built only
#            with --target cuda-smoke
#   runtime  the image (default target, the last stage): hardened +
#            /opt/sprut-worker/lib (root-owned, no group/other write), run as
#            the user 65532
#
# Every install is pip --require-hashes --no-deps --only-binary :all: from a
# lock written by scripts/lock.sh: no sdist builds, no compiler, no credentials.
# Each lock is installed from its own single index (--index-url, never an extra
# index): pytorch-cpu.txt (torch and torchvision CPU builds only) from
# https://download.pytorch.org/whl/cpu, pytorch-cuda.txt (the CUDA build of
# torch only) from the index it names itself, every other lock from PyPI; no
# other network access at build time. The image holds no model weights (.dockerignore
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

# The program of the CUDA smoke image: the package root, sprut_worker/cuda_smoke
# and the stop handling it shares with the diagnostic program (program.py; not
# its entry point). VERSION is written and the code compiled as in deps.
FROM base AS cuda-smoke-src
COPY src/sprut_worker/__init__.py /out/sprut_worker/__init__.py
COPY src/sprut_worker/cuda_smoke /out/sprut_worker/cuda_smoke
COPY src/sprut_worker/diagnostic/__init__.py src/sprut_worker/diagnostic/program.py \
     /out/sprut_worker/diagnostic/
ARG VERSION=0.0.0-dev
RUN case "$VERSION" in \
      ""|*[!0-9A-Za-z.+-]*) echo "invalid VERSION: $VERSION" >&2; exit 1 ;; \
    esac \
 && printf '"""Version of the worker; written by the image build."""\n\n__version__ = "%s"\n' "$VERSION" \
      > /out/sprut_worker/_version.py \
 && python -m compileall -q --invalidation-mode unchecked-hash /out/sprut_worker \
 && chmod -R u=rwX,go=rX /out

# The CUDA build of torch in the interpreter's own site-packages (python3 -I
# uses no PYTHONPATH). Installed right here, not copied from another stage, so
# the build never holds these gigabytes twice, and in a stage without sources
# or VERSION, so it is rebuilt only when a lock or the base changes. pip comes
# from the base image through a bind mount (hardened has none, and none stays);
# the locks are bind mounts too. Two layers, one per lock and index; pip check
# runs in the second, before the removals.
# Removed in the layer that installs them, because this program never uses them:
# triton (0.9 GB, only for torch.compile), the headers and static libraries for
# building extensions, console scripts, man pages, and the .pth file of
# setuptools. No other library is removed: cuDNN opens its parts by name at run
# time, so what a GPU needs of it cannot be told from the link dependencies.
FROM hardened AS cuda-smoke-libs
RUN --mount=type=bind,from=base,source=/usr/local/lib/python3.12/site-packages,target=/run/pip \
    --mount=type=bind,source=requirements/pytorch-cuda.txt,target=/run/pytorch-cuda.txt \
    site=/usr/local/lib/python3.12/site-packages \
 && index="$(sed -n 's|^    # from \(https://download\.pytorch\.org/whl/cu[0-9]\{3\}\)$|\1|p' /run/pytorch-cuda.txt)" \
 && test -n "$index" \
 && PYTHONPATH=/run/pip python -m pip install --quiet --disable-pip-version-check --no-cache-dir \
      --require-hashes --no-deps --only-binary :all: \
      --index-url "$index" --target "$site" -r /run/pytorch-cuda.txt \
 && rm -rf "$site/bin" "$site/share" "$site/torch/include"
RUN --mount=type=bind,from=base,source=/usr/local/lib/python3.12/site-packages,target=/run/pip \
    --mount=type=bind,source=requirements/cuda-smoke.txt,target=/run/cuda-smoke.txt \
    site=/usr/local/lib/python3.12/site-packages \
 && PYTHONPATH=/run/pip python -m pip install --quiet --disable-pip-version-check --no-cache-dir \
      --require-hashes --no-deps --only-binary :all: \
      --index-url https://pypi.org/simple --target "$site" -r /run/cuda-smoke.txt \
 && PYTHONPATH=/run/pip python -m pip check \
 && rm -rf "$site/bin" "$site/share" "$site/distutils-precedence.pth" \
      "$site/triton" "$site"/triton-*.dist-info \
 && find "$site/nvidia" -type d -name include -prune -exec rm -rf {} + \
 && find "$site/nvidia" -type f -name '*.a' -delete

# The CUDA smoke image: as the diagnostic image above (user, entry point, no
# CMD, VOLUME or HEALTHCHECK, /sprut/state, labels), plus the CUDA build of
# torch. It sets no NVIDIA_* variable, and must not: the clients refuse one
# (section 7.2 item 2), because it could widen the GPU selection.
FROM cuda-smoke-libs AS cuda-smoke
RUN install -d -o 65532 -g 65532 -m 0700 /sprut/state
COPY --from=cuda-smoke-src /out/sprut_worker /usr/local/lib/python3.12/site-packages/sprut_worker
ARG VERSION=0.0.0-dev
LABEL org.opencontainers.image.title="sprut-worker-cuda-smoke" \
      org.opencontainers.image.description="Sprut CUDA smoke image (one GPU, CUDA smoke protocol 1)" \
      org.opencontainers.image.source="https://github.com/alexindacomp/sprut-worker" \
      org.opencontainers.image.version="${VERSION}" \
      io.github.alexindacomp.sprut-worker.cuda-smoke.protocol-version="1"
USER 65532:65532
WORKDIR /
ENTRYPOINT ["/usr/local/bin/python3", "-I", "-m", "sprut_worker.cuda_smoke"]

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
