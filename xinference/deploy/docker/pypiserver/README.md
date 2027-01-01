# xinference-pypiserver image

Builds `xprobe/xinference-pypiserver`: a [pypiserver](https://github.com/pypiserver/pypiserver)
preloaded with the index-compatible wheels the xinference runtime may install
into per-model virtual environments, for offline / air-gapped deployments. It
is the default package source of the `offline` compose profile in
`xinference/deploy/docker` (see the "Offline / Air-gapped Deployment" section
of the Docker Compose docs).

The mirror's GPU stack targets CUDA 13.0 and Python 3.12 (matching the
`xprobe/xinference` runtime image). CUDA 12.8/12.9 remain supported by online
runtime installs, but their stacks are not included in this prebuilt mirror.
The mirror also carries only the CPU build of `xllamacpp`; its GPU wheels come
from a separate CUDA-specific index. Preinstall the matching GPU wheel in a
custom runtime image when llama.cpp GPU acceleration is required air-gapped.

Git and non-wheel direct references bypass package indexes. The generator
records them and the selfcheck reports them as unsupported by the bundled
mirror. With `XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL=1`, the runtime rejects
remote references before attempting egress. Preinstall those exact source
revisions in a custom runtime image when the corresponding model is needed
air-gapped.

## How the build works

1. **`generate_package_lists.py`** loads `ENGINE_VIRTUALENV_PACKAGES` and the
   marker-filtering logic straight from the xinference sources (no install),
   so the lists cannot drift from what the runtime installs. It emits one
   requirement set per engine (including the union of its format-scoped
   optional dependencies), the per-model concrete pins, direct wheel URLs and
   unsupported direct references, filtered for the target platform/CUDA.
   The `git.txt` manifest and its `git` count include Git dependencies and
   other non-wheel direct references, such as source archives.
   Audio8-TTS's SGLang-Omni dependencies are omitted from the mirror while
   that model path requires a remote source archive.
   Recipes that declare online-only installation are listed in
   `manifest.json` under `online_only_model_engines` with the reason for
   each exclusion.
   Runtime venvs select only the dependencies for the launched model and format.
   Known integrations awaiting an upstream release are explicitly recorded in
   `manifest.json` as `deferred_model_pins`. Preflight checks these requirements
   and warns when a published candidate becomes available, prompting removal of
   the exception.
2. **`download_packages.py`** first locks the exact shared runtime pins from
   `xinference/deploy/docker/requirements-runtime.txt`, then locks each engine
   set with `uv pip compile`, and fetches the fully-pinned locks with
   `pip download --no-deps` — one coherent resolution per engine, so unpinned
   specs cannot fan out into many versions. Each model pin gets a separate
   wheel-only resolution against the shared constraints. Two model stacks
   use narrower constraints to avoid pulling in extra Torch builds. SGLang
   ranges that allow the highest version explicitly pinned by a model on
   all platforms try that version first. DeepDoc's GPU extra tries the
   runtime Torch pin alone so it can resolve its older dependencies.
   Both uv and pip keep the original requirement, including its extras,
   and retry on conflicts. If only unconstrained retries introduce the newest
   Torch version, the downloader tries the next highest version already
   selected. It keeps the smaller plan only when every affected pin resolves
   with the same root wheel and all replacement wheels are already planned
   from the same indexes. The resolver reuses build-local copies of the
   small CUDA index directories and falls back to live indexes if copying
   fails. When multiple PyTorch CUDA indexes offer the same version, the
   image's CUDA channel takes priority. This keeps ARM64 wheels with identical
   filenames aligned with the engine downloads. Downloads use the original
   indexes. Up to four workers fetch
   batches of unique wheels, keeping distinct versions and sources separate.
   Pins without a complete wheel plan go through the original pip resolver
   with their own extras and indexes. When the shared constraints fail, pip
   retries with only an upper bound on Torch based on the highest downloaded
   version, then without constraints if needed. The build report lists
   successful Torch-constrained retries in `torch_constrained_fallbacks`.
   Direct wheel URLs are downloaded with
   their dependencies, and source archives are built into wheels. Unsupported
   direct references are recorded and skipped by the downloader.
   Hash mismatches are retried with pip's cache disabled, up to three attempts
   in total. Persistent hash mismatches fail the build. Source archive fallbacks
   preserve requested extras when fetching the built wheel's dependencies,
   including when the same base wheel is already in the mirror.
   For Linux arm64, the mirror builds `minicpmo-utils` 1.0.5 and 1.0.6
   from their source releases with a `+xinference.1` local version suffix
   when selected. These builds use `decord2==3.4.0` for the `decord` module
   on Linux arm64 because `decord==0.6.0` only ships Linux x86-64 wheels.
   The MiniCPM-o `[all]` extra still includes the speech dependencies.
3. **`selfcheck.py`** (a dedicated build stage) re-resolves every
   shared runtime constraint, index-compatible engine set, pin and direct wheel
   against the baked mirror alone (`--disable-fallback`). The selfcheck server
   caches package directory entries and file digests across resolver requests
   and uses polling to keep read-only file access from invalidating the cache.
   Any resolution gap fails the image build. The selfcheck reports Git and
   non-wheel direct references as unsupported.

The generation manifest and download report are baked into the image under
`/data/manifest/` for debugging (`report.json` lists total size, packages with
multiple versions, model pins that needed pip resolution, and any sdists
that could not be built into wheels).

## Building locally

PRs run a lightweight dependency preflight for Linux amd64 and arm64 on Python
3.12. The release workflow runs the same gate before starting Docker builds.
It fetches only Simple API index metadata, checks version ranges, Requires-Python
and wheel Python/architecture tags for the same manylinux 2.35 target as the
build, and accepts published sdists. The CUDA index comes from each manifest;
a regression test keeps the default Python target aligned with the Dockerfile.
It does not download artifacts, install engines or build images. Index request errors fail
the check rather than silently dropping requirements.

This catches unpublished requirements before a long build.
It does not resolve transitive dependencies, prove that sdists compile or check
all native platform requirements (such as external system libraries). The full
image build and offline selfcheck remain required for releases.

Run the same quick check from the repository root:

```bash
python -m pip install pydantic packaging orjson pytest uv \
  'pypiserver[cache]==2.3.2' watchdog==7.1.1
python -m pytest -q --confcutdir=xinference/deploy/docker/pypiserver/tests \
  xinference/deploy/docker/pypiserver/tests
for arch in amd64 arm64; do
  python xinference/deploy/docker/pypiserver/generate_package_lists.py \
    --platform "$arch" --out "/tmp/mirror-$arch"
done
python xinference/deploy/docker/pypiserver/check_package_availability.py \
  --manifest-dir /tmp/mirror-amd64 --manifest-dir /tmp/mirror-arm64 \
  --runtime-constraints xinference/deploy/docker/requirements-runtime.txt
```

From the repository root:

```bash
docker build -f xinference/deploy/docker/pypiserver/Dockerfile.pypiserver \
  --build-arg PLATFORM=amd64 -t xinference-pypiserver:amd64 .
```

Build args: `PLATFORM` (amd64/arm64), `CUDA_SUFFIX` (default cu130), and
`PYTHON_VERSION` (default 3.12). Runtime package versions come exclusively from
`xinference/deploy/docker/requirements-runtime.txt`, which is also consumed by
the slim GPU runtime Dockerfile.

CI (`.github/workflows/build-pypiserver-image.yaml`) builds both architectures.
By default, manual runs test layer compression and image export without
publishing or retaining an image artifact. To publish a multi-arch manifest
for the requested `image_tag`, set `push_to_dockerhub`. Only release tags
publish both `:<tag>` and `:latest`. The first authenticated push creates the
Docker Hub repository if it does not exist yet.

## Verifying offline behavior end to end

Use the air-gap compose override, which moves xinference and the mirror onto
an `internal` Docker network with no external routing:

```bash
cd xinference/deploy/docker
cp offline.env.example offline.env
# uncomment the [global] block in pip.conf
docker compose --profile offline \
  -f docker-compose.yml -f docker-compose.airgap.yml up -d
```

Then launch a model with a virtual environment and confirm in the worker log
that the install settings carry the private index, e.g.:

```
Installing packages [...] with settings(index_url=http://xinference-pypiserver:8080/simple, ...)
```

A quick way to confirm traffic actually flows through the mirror is comparing
the mirror container's TX byte counter before/after the launch:

```bash
docker compose exec xinference-pypiserver \
  sh -c 'cat /sys/class/net/eth0/statistics/tx_bytes'
```
