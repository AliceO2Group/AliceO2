#!/bin/bash
# Convert the reconstructed B0 and B+ data (data/B0, data/BPlus) to Mille format for the MFT alignment (o2data2mille.sh):
# the outputs go to /data1/mftAlg/mille_B0 and /data1/mftAlg/mille_BPlus.
# Usage: ./mkMille.sh [B0|BPlus ...]   (default: both)

BASE=/data1/mftAlg
DATA=$BASE/data

#source $O2_ROOT/share/Detectors/Align/scripts/setenv_align.sh

export ALGConfig=/home/shahoian/alice/O2/Detectors/Align/doc/MFT_RB_all.json
export ALGDetList="MFT"
export ALGTrackSrc="ITS-TPC,ITS-TPC-TRD,ITS-TPC-TOF,ITS-TPC-TRD-TOF,ITS,MFT"
export ALGNLanes=20
export ALGNThreads=${ALGNThreads:-3}
export ALGPrefDir=${ALGPrefDir:-$BASE}
export ALGRemap=${ALGRemap:-"--condition-remap file:///data1/mftAlg/CDBIni=GLO/Config/GeometryAligned,ITS/Calib/Align,ITS/Config/Geometry,MFT/Calib/Align,MFT/Config/Geometry,TRD/Calib/Align,TOF/Calib/Align,GLO/Param/MatLUT"}
export ALGMaxTF=${ALGMaxTF:-100000}

#export ALGExtraConf="AlignParams.MFTMaxDCAPV=0."

samples=("$@")
#[[ ${#samples[@]} -eq 0 ]] && samples=(B0 BPlus)
[[ ${#samples[@]} -eq 0 ]] && samples=(B0Bis BPlusBis)
#[[ ${#samples[@]} -eq 0 ]] && samples=(B0Bis)

for smp in "${samples[@]}"; do
  if [[ ! -d $DATA/$smp ]]; then
    echo "No input directory $DATA/$smp"
    exit 1
  fi
  export ALGOutDir="mille_${smp}"
  outDir=${ALGPrefDir:+$ALGPrefDir/}${ALGOutDir:+$ALGOutDir/}
  echo "smp=$smp ALGOutDir=$ALGOutDir outDir=$outDir"
  #  continue
  mkdir -p $outDir
  echo "$DATA/$smp" > $outDir/data.list
  echo "Converting $DATA/$smp to $outDir"
  # o2data2mille.sh reports a failed workflow in its log rather than by its exit status
  ALGDataList=$outDir/data.list bash ${O2_ROOT}/share/Detectors/Align/scripts/o2data2mille.sh > $outDir/o2data2mille.log 2>&1 < /dev/null
  if [[ $? -ne 0 ]] || grep -q "failed" $outDir/o2data2mille.log; then
    echo "Conversion of $smp failed, see $outDir/o2data2mille.log"
    exit 1
  fi
done
