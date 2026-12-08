#!/bin/bash

: ${CPUScaling:=2}
export ALGNCores=${ALGNCores:-$(nproc --all)}
export ALGNLanes=${ALGNLanes:-$((ALGNCores/CPUScaling))}
export ALGNThreads=${ALGNThreads:-$CPUScaling}

# --- input
export ALGDataDir=${ALGDataDir:-}                # input data directory (stage 1)
export ALGDataList=${ALGDataList:-}              # text file with the list of input data directories
export ALGWFScript=${ALGWFScript:-algwfProc.sh}  # script name to run the workflow (stage 1: o2 to mille data and stage 2:pede results postprocessing)

# mean vertex priors timeslots (calibration intevals), created e.g. by CreateTimeSlots.C
export ALGMVSlots=${ALGMVSlots:-}                # AlignParams.MVTimeSlotsJson

# some weak mode constraints require statistics per DOF, this allows to pass e.g. merged procStat.root file
export ALGProcStat=${ALGProcStat:-}              # AlignParams.statInFile (saved ProcessingStats)

export ALGTimeStamp=${ALGTimeStamp:-}            # condition timestamp of the data, must be explicitly set for objects creation

# if the mille data is produced with custom initial geometry, to propely add the obtained pede solution
# on top of this geometry, its path has to be provided
export ALGStartGeom=${ALGStartGeom:-}            # directory with the initial alignment/CCDB layout

export ALGPedeDone=${ALGPedeDone:-}              # if set, skip steering generation and pede call in the solPede.sh script
export ALGSkipMilleSteer=${ALGSkipMilleSteer:-}  # if set, do not regenerate the steering files (conditioned by not having ALGPedeDone set)

# Common settings; every variable can be overridden from the caller's environment. Scripts sourcing this file
# must not modify these variables (a per-call value is passed as a command prefix).

# --- workflow / Mille stages (algwfProc.sh and its callers)
export ALGRunOpt=${ALGRunOpt:-"-b --run"}        # options appended to the DPL workflows
export ALGMaxTF=${ALGMaxTF:--1}                  # max. number of TFs to read
export ALGPrefDir=${ALGPrefDir:-.}               # root of the per-input output directories
export ALGOutDir=${ALGOutDir:-}                  # subdirectory of ALGPrefDir for the outputs
export ALGOutType=${ALGOutType:-}                # --output of the workflow (MilleData,MilleSteer,MilleRes,...)
export ALGConfig=${ALGConfig:-}                  # dofConfigJson
export ALGConfString=${ALGConfString:-}          # --configKeyValues string
export ALGExtraConf=${ALGExtraConf:-}            # extra configKeyValues appended to ALGConfString
export ALGExtraOpt=${ALGExtraOpt:-}              # extra workflow options
export ALGMergeMilleData=${ALGMergeMilleData:-}  # merge mille bin data if this is 1
export ALGDetList=${ALGDetList:-}
export ALGTrackSrc=${ALGTrackSrc:-}
export ALGRemap=${ALGRemap:-}                    # --condition-remap option
export ALGSTartMille=${ALGSTartMille:-}          # AlignParams.startFromMilleRes
export ALGTFThrottle=${ALGTFThrottle:-}          # --timeframes-rate-limit, default = number of lanes
export ALGShmSize=${ALGShmSize:-16000000000}    # --shm-segment-size
export ALGDbgFrac=${ALGDbgFrac:-0.1}             # AlignParams.debugTracksFraction

# --- solution stage (solPede.sh)

export ALGMPSteer=${ALGMPSteer:-}                # pede steering file

export ALGNoWeakModes=${ALGNoWeakModes:-}        # if set, skip WeakModesDiag

# --- checkResid stage (runCheckResid.sh)
export ALGPVStat=${ALGPVStat:-1}                 # 0: no PV constraint
export ALGPVConstr=${ALGPVConstr:-true}
export ALGResidConfig=${ALGResidConfig:-}        # checkresid.* configKeyValues
export ALGResidKeyValues=${ALGResidKeyValues:-}  # extra configKeyValues
export ALGResidExtraOpt=${ALGResidExtraOpt:-}    # extra workflow options

# >> set of utils ------------------------------- >>

# merge text, root or bin (mille) files
merge() # args: dest_file inp1 [inp2 ...]
{
  if [[ $# -lt 2 ]]; then
    echo "merge expects at least one output and one input file"
    exit 1
  fi
  local outf=$1
  shift
  if [[ "$outf" == *.root ]] ; then
    echo "executing: hadd $outf $@"
    hadd -f $outf "$@"
  elif [[ "$outf" == *.bin ]] ; then
    echo "executing: cat $@ > $outf"
    cat "$@" > $outf
  else
    echo "Unknown file types $@ -> $outf provided for merging"
    exit 1
  fi
  [[ -f $outf ]] && rm "$@"
}

# require_env VAR [VAR ...]: exit with an error unless all the named env. variables are set to non-empty values
require_env()
{
  local var missing=""
  for var in "$@"; do
    [[ -z ${!var} ]] && missing+=" $var"
  done
  if [[ -n $missing ]]; then
    echo "Required environment variable(s) not set:$missing; see setenv_align.sh for their meaning"
    exit 1
  fi
}

#truncateLog <FILE> <SIZE>: keep the first and last SIZE/2 bytes if FILE exceeds SIZE.
truncate_log() {
  ${O2_ROOT}/share/Detectors/Align/scripts/truncateLog.sh "$@"
}

# << set of utils ------------------------------- <<

