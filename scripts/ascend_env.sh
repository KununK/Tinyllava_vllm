#!/usr/bin/env bash
# Source this file before running the Ascend environment.

source "${TINYLLAVA_CANN_ROOT:-/usr/local/Ascend/cann}/set_env.sh" || return
source "${TINYLLAVA_NNAL_ATB_ROOT:-/usr/local/Ascend/nnal/atb}/set_env.sh" || return

_tinyllava_driver="${TINYLLAVA_ASCEND_DRIVER_ROOT:-/usr/local/Ascend/driver}/lib64"
export LD_LIBRARY_PATH="${_tinyllava_driver}:${_tinyllava_driver}/common:${_tinyllava_driver}/driver${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
unset _tinyllava_driver
