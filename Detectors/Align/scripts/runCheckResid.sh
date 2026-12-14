#!/bin/bash
source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh
export DPL_REPORT_PROCESSING=1

# run check-resid workflow IN THE FOLDER containing the O2 data. Use provided CCDB remapping.

pvConstr=$ALGPVConstr
[[ $ALGPVStat == "0" ]] && pvConstr="false"

echo "ALGRemap = $ALGRemap, ALGNLanes = $ALGNLanes ALGResidConfig=$ALGResidConfig ALGNThreads=$ALGNThreads ALGPVStat=$ALGPVStat ALGPVConstr=$pvConstr"

GLOSET="--shm-segment-size ${ALGShmSize}  --timeframes-rate-limit ${ALGNLanes} --timeframes-rate-limit-ipcid $(($(date +%s%3N) % 1234568))"
PVCONF=";pvertexer.useMeanVertexConstraint=false;pvertexer.meanVertexExtraErrSelection=0.2;pvertexer.iniScale2=100;pvertexer.acceptableScale2=10.;"

cmd="o2-reader-driver-workflow --max-tf ${ALGMaxTF:--1}  $GLOSET --hbfutils-config o2_tfidinfo.root,upstream | \
o2-check-resid-workfow $ALGRemap $GLOSET $ALGResidExtraOpt --nthreads ${ALGNThreads:-1} --hbfutils-config o2_tfidinfo.root,upstream --pipeline check-resid:${ALGNLanes:-1} \
--configKeyValues \"checkresid.addPVAsCluster=${pvConstr};${ALGResidConfig};${PVCONF};$ALGResidKeyValues\"  --run -b"

echo "Running $cmd"
eval $cmd
rc=$?
if [[ $rc -ne 0 ]] ; then
  echo "check-resid workflow failed with status $rc"
  exit $rc
fi

ls -rlat *.root


if [[ -f checkResid_t0_hman.root ]] ; then
  echo "Merging $(ls checkResid_t*_hman.root)"
  hadd -f checkResid_hman.root checkResid_t*_hman.root || { echo "hadd of checkResid_t*_hman.root failed"; exit 1; }
  rm checkResid_t*_hman.root
fi

if [[ -f checkResid_t0.root ]] ; then
  echo "Merging $(ls checkResid_t*.root)"
  hadd -f checkResid.root checkResid_t*.root || { echo "hadd of checkResid_t*.root failed"; exit 1; }
  rm checkResid_t*.root
fi
