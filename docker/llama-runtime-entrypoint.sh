#!/bin/bash
# Entrypoint for the llama.cpp runtime image (docker/llama-runtime.Dockerfile).
#
# The image carries only llama-server and the Vulkan runtime, so there is no
# oneAPI setvars.sh to source. If the first argument is a llama binary it is
# executed directly (used by `docker run ... llama-bench`), otherwise the
# arguments are passed to llama-server.
set -e

case "${1:-}" in
  -*)   set -- /llama/bin/llama-server "$@" ;;
  /*)   : ;;
  *)    set -- "/llama/bin/$1" "${@:2}" ;;
esac

exec "$@"
