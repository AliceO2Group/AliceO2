#!/bin/bash

# run pede over existing mille data, convert solution to CCDB objects

source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

ulimit -n 5000

require_env ALGTimeStamp ALGConfig ALGDetList ALGWFScript
[[ -z $ALGPedeDone ]] && require_env ALGMPSteer   # pede steering file, needed unless pede was run already

remap=$ALGRemap
USECDB=""
echo "Imposed remapping for millepede.res -> alignment conversion: $remap"

#  copy initial geometry stuff
if [[ -n ${ALGStartGeom} ]] && [[ ${ALGStartGeom} != "none" ]] ; then
    echo "Fetching initial geometry from ${ALGStartGeom}"
    for det in GLO ITS TPC TRD TOF MFT MCH ; do
 algName="${ALGStartGeom}/${det}_alignment.root"
 if [[ -f "$algName" ]] ; then
     cp ${algName} ./
            echo "Copied $algName to $(pwd)/"
 fi
 if [[ -d ${ALGStartGeom}/${det} ]] ; then
     echo "Sync ${ALGStartGeom}/${det} to $(pwd)/"
     rsync -av ${ALGStartGeom}/${det} ./
     [[ "0$USECDB" != "0" ]] && USECDB+=","
     if [[ $det == "GLO" ]] ; then
  USECDB+="GLO/Config/GeometryAligned"
     else
  USECDB+="${det}/Calib/Align"
     fi
 fi
    done
fi
[[ -z $remap ]] && [[ "0$USECDB" != "0" ]] && remap="--condition-remap file://$(pwd)=$USECDB"
echo "Final remapping for millepede.res -> alignment conversion: remap=$remap"

if [[ -f ./$ALGWFScript ]] ; then
  script=$(realpath ./$ALGWFScript)
  echo "Using local workflow script $script"
elif [[ -f ${O2_ROOT}/share/Detectors/Align/scripts/$ALGWFScript ]] ; then
  script=${O2_ROOT}/share/Detectors/Align/scripts/$ALGWFScript
  echo "Using workflow script $script"
else
  echo "Workflow script $ALGWFScript is found neither in $(pwd) nor in ${O2_ROOT}/share/Detectors/Align/scripts/"
  exit 1
fi

if [[ -z $ALGPedeDone ]] ; then
   if [[ -z $ALGSkipMilleSteer ]] ; then
     ALGDataDir="N/A" ALGRemap="$remap" ALGOutType="MilleSteer" $script || { echo "Steering file generation failed"; exit 1; }
   fi
   pede ${ALGMPSteer} | tee pede.log
   pedeStatus=${PIPESTATUS[0]}
   if [[ $pedeStatus -ne 0 ]] ; then
     echo "pede failed with status $pedeStatus, see $(pwd)/pede.log"
     exit $pedeStatus
   fi
fi

if [[ ! -f millepede.res ]] ; then
   echo "millepede.res file is not in the `pwd`"
   exit 1
fi

${O2_ROOT}/share/Detectors/Align/scripts/label_mille_results.py || { echo "label_mille_results.py failed"; exit 1; }
outType="MilleRes"
[[ -z $ALGNoWeakModes ]] && outType+=",WeakModesDiag"
ALGDataDir="N/A" ALGRemap="$remap" ALGOutType=$outType $script || { echo "MilleRes conversion failed"; exit 1; }
[[ -z $ALGNoWeakModes ]] && root -b -q ${O2_ROOT}/share/Detectors/Align/scripts/drawWeakModes.C+

TIMESTAMP="$ALGTimeStamp"  ${O2_ROOT}/share/Detectors/Align/scripts/makeCDB.sh || { echo "makeCDB.sh failed"; exit 1; }

