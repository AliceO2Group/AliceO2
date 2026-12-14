#!/bin/bash

# Produce Millepede debug files for in the local folder milleDebug, using eventual geometry fils in the current directory
# used to check the results of the alingment (as an alternative or in addition to checResid workflow, which works for ITS only)

export ALGDbgFrac="1."

if [[ -d $(pwd)/GLO/Config/GeometryAligned ]] ; then
    : ${ALGRemap:="--condition-remap file://$(pwd)=GLO/Config/GeometryAligned"}
fi
export ALGPrefDir="$(pwd)/milleDebug"
export ALGOutType="ProcessData"
export ALGMaxTF=${ALGMaxTF:-10000}
#export ALGExtraConf=${ALGExtraConf:-"AlignParams.useMultiTrackPVConstraintMFT=2;AlignParams.maxTracksPerMultiTrackPVMFT=4;"}
source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

#${O2_ROOT}/share/Detectors/Align/scripts/o2data2mille.sh
/data1/mftAlg/mkMille.sh B0 BPlus

