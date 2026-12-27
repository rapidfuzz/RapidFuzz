#!/bin/bash
SCRIPTPATH="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 || exit ; pwd -P )"

ulimit -c unlimited
"$@"
status=$?
# pytest-xdist reports a crashed worker as a regular test failure, so look for a
# core dump after any failure
if [[ $status -ne 0 ]] && coredumpctl list &> /dev/null; then
    coredumpctl gdb -1 -A "--batch -x $SCRIPTPATH/backtrace"
fi
exit $status
