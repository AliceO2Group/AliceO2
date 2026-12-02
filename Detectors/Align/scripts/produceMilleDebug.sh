#!/bin/bash

# Produce Millepede debug files for in the local folder milleDebug, using eventual geometry fils in the current directory
# used to check the results of the alingment (as an alternative or in addition to checResid workflow, which works for ITS only)

source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

require_env ALGDataList ALGDetList ALGTrackSrc ALGConfig ALGWFScript

export ALGExtraConf+=";GPU_rec_trd.minTrackPt=0.3;;GPU_rec_trd.trkltResRPhiIdeal=0.2;GPU_rec_trd.trkltResVsTanPhiMisalign=1.;"

if [[ -d $(pwd)/GLO/Config/GeometryAligned ]] ; then
    : ${ALGRemap:="--condition-remap file://$(pwd)=GLO/Config/GeometryAligned"}
fi
export ALGPrefDir="milleDebug"
export ALGOutType="ProcessData"
${O2_ROOT}/share/Detectors/Align/scripts/o2data2mille.sh

