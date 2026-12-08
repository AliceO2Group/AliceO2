#!/bin/bash

source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

require_env ALGDataDir ALGConfig ALGDetList ALGDbgFrac

export ALICEO2_CCDB_CURL_TIMEOUT_DOWNLOAD=200
export DPL_DISABLE_TPC_TRIGGER_READER=1
export DPL_REPORT_PROCESSING=1

: ${ALGConfString:="AlignParams.dofConfigJson=$ALGConfig;AlignParams.debugTracksFraction=$ALGDbgFrac;${ALGSTartMille:+AlignParams.startFromMilleRes=$ALGSTartMille;}${ALGMVSlots:+AlignParams.MVTimeSlotsJson=$ALGMVSlots;}${ALGProcStat:+AlignParams.statInFile=$ALGProcStat;}$ALGExtraConf;"}

: ${ALGTFThrottle:=$ALGNLanes}
: ${ALGOutType:="MilleData,MilleSteer"}


if [[ $ALGOutType == *"MilleRes"* ]] || [[ $ALGOutType == "MilleSteer" ]] || [[ $ALGOutType == *"WeakModesDiag"* ]] || [[ $ALGOutType == "Regularize" ]]  ; then
  require_env ALGTimeStamp   # condition timestamp, goes to HBFUtils.startTime
  cmd="o2-barrel-alignment-workflow ${ALGRemap} ${ALGExtraOpt} --shm-segment-size ${ALGShmSize} --disable-mc  --detectors ${ALGDetList}  --output $ALGOutType --hbfutils-config hbfutils --configKeyValues \"HBFUtils.startTime=$ALGTimeStamp;${ALGConfString}\" ${ALGRunOpt}"
  echo "Extracting $ALGOutType with"
  echo "Executing $cmd"
  eval $cmd > algwf.log
  exit $?
fi

require_env ALGTrackSrc   # reading the data needs the track sources

GLOSET="--shm-segment-size ${ALGShmSize} --hbfutils-config ${ALGDataDir}/o2_tfidinfo.root,upstream --timeframes-rate-limit ${ALGTFThrottle} --timeframes-rate-limit-ipcid $(($(date +%s%3N) % 1234567))"

cmd="o2-reader-driver-workflow $GLOSET --max-tf ${ALGMaxTF:--1} | \
o2-barrel-alignment-workflow ${ALGRemap} ${ALGExtraOpt} $GLOSET --disable-mc --pipeline barrel-alignment:${ALGNLanes}  --input-dir $ALGDataDir --nthreads ${ALGNThreads} --output ${ALGOutType} \
--track-sources ${ALGTrackSrc} --detectors ${ALGDetList} \
--configKeyValues \"$ALGConfString;\" ${ALGRunOpt} "

echo "Executing: $cmd"
eval "$cmd" > algwf.log
rc=$?
if [[ $rc -ne 0 ]] ; then
  echo "Workflow failed with status $rc, see $(pwd)/algwf.log"
  exit $rc
fi
truncate_log algwf.log

[[ -f debug_alg_0.root ]] && merge debug_alg.root debug_alg_*.root
[[ -f procStat_0.root ]] && merge procStat.root procStat_*.root
exit 0

