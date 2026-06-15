#!/bin/bash
source ${O2Align_ROOT:-~/alice/O2Align/install}/share/scripts/setenv_align.sh
: ${WDir:=/data0/devAlg/tests}
: ${ResidDest:=$PWD}
: ${ResidPref:=AlgRS}


procDir()  # args: directory name
{
  if [[ $# -lt 2 ]]; then
      echo "procDir expects arguments: <dataDir> <jobName>"
    exit 1
  fi
  ddir=$1
  DNAME=$2
  pushd $1
  echo "Processing in dir $ddir Name=$DNAME ALGPVStat=$ALGPVStat"
  ALGResidExtraOpt=$ALGResidExtraOpt ALGResidConfig="$ALGResidConfig;checkresid.doIBOBresiduals=true;" ALGRemap=$ALGRemap ALGNLanes=8 ALGNThreads=4 ALGMaxTF=${ALGMaxTF} ALGPVStat=${ALGPVStat}  $script
  if [[ -f checkResid.root ]] ; then
      cmd="mv checkResid.root ${ResidDest}/checkResid_${DNAME}_${ResidPref}_PV${ALGPVStat}.root"
      echo "running: $cmd"
      eval $cmd
  else
      echo "Output residuals tree for $DNAME is absent in $ddir"
  fi
  if [[ -f checkResid_hman.root ]] ; then
      cmd="mv checkResid_hman.root ${ResidDest}/checkResid_${DNAME}_hman_${ResidPref}_PV${ALGPVStat}.root"
      echo "running: $cmd"
      eval $cmd
  else
      echo "Output residuals hman for $DNAME is absent in $ddir"
  fi
  popd
}

#ALGResidExtraOpt="--no-tree --draw-report"
script="${WDir}/runCheckResid.sh"


: ${ALGResidConfig:="checkresid.nBinsPhi=100;checkresid.nBinsZ=100;checkresid.nBinsTgl=60;"}
#: ${ALGResidConfig:="checkresid.nBinsPhi=100;checkresid.nBinsZ=100;checkresid.nBinsTgl=60;checkresid.skipLr=1;"}


: ${ALGRemap:="--condition-remap file://$(pwd)=GLO/Config/GeometryAligned"}


ALGMaxTF=4000 procDir ${WDir}/../data/B0 LHC25ab_562862
ALGMaxTF=12000 procDir ${WDir}/../data/BPlus LHC25ab_562837
ALGMaxTF=8000 procDir ${WDir}/../data/BMinus LHC25ah_564644
#procDir /dataHD/OO/LHC25ae_run00564356 LHC25ae
