#!/usr/bin/env bash
#
# Hybrid generator example showing how one generator can serve several entries of the
# configuration with 'label' and 'ref' (hybridreuse.json in this folder).
set -x

[ ! "${O2_ROOT}" ] && echo "Error: This needs O2 loaded" && exit 2

NEV=20
more=""
JOBS=2

usage()
{
    cat <<EOH
Usage: $0 [OPTIONS]

Options:

  -m,--more    CONFIG      More configurations ($more)
  -n,--nevents EVENTS      Number of events ($NEV)
  -j,--jobs    JOBS        Number of jobs ($JOBS)
  -h,--help                Print these instructions
  --                       Rest of command line sent to o2-sim

COMMAND must be quoted if it contains spaces or other special
characters

Below follows the help output of o2-sim

EOH
}

if [ "$#" -lt 2 ]; then
    echo "Running with default values"
fi

while test $# -gt 0 ; do
    case $1 in
        -m|--more)    more="$2" ; shift ;;
        -n|--nevents) NEV=$2 ; shift ;;
        -j|--jobs)    JOBS=$2 ; shift ;;
        -h|--help) usage; o2-sim --help full ; exit 0 ;;
        --)           shift ; break ;;
        *) echo "Unknown option '$1', did you forget '--'?" >/dev/stderr
           exit 3
           ;;
    esac
    shift
done

# The 8 entries of the configuration are served by 3 generators. With equal fractions and 8 events
# each entry is used exactly once, so the sub-generator ID of every entry shows up in the output.
# Run with --logseverity DEBUG to also see the description registered for each entry.
${O2_ROOT}/bin/o2-sim --noGeant -j $JOBS -g hybrid -n $NEV --seed 12345 -o genevents \
    --configKeyValues "GeneratorHybrid.configFile=$PWD/hybridreuse.json;${more}"
