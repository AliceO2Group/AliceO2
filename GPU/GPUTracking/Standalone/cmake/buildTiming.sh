#!/bin/bash
# Launcher for the build steps of the standalone build when GPUCA_BUILD_TIMING is set in config.cmake: runs the command and appends
# "real [s], user [s], sys [s], max RSS [kB], step, language, target, file / command" (tab-separated) to the log. Slowest steps: sort -rn <log> | head
# usage: buildTiming.sh <log> <step> <language> <target> <file> -- command...
log=$1; step=$2; lang=$3; tgt=$4; file=$5; shift 6
[ "$step" = custom ] && file=$(echo "$*" | tr '\t\n\\' '  /' | cut -c1-400)
fmt="%e\t%U\t%S\t%M\t$step\t$lang\t$tgt\t${file//%/%%}"
if [ "$1" = "!" ]; then # Shell negation in a custom command
  shift
  /usr/bin/time -q -a -o "$log" -f "$fmt" "$@"
  [ $? -ne 0 ]
  exit $?
fi
exec /usr/bin/time -q -a -o "$log" -f "$fmt" "$@"
