#!/bin/bash
# Closure test of the IB chip RY (rotation about the sensor normal): the sawtooth of dy vs Z with the 3 cm
# period seen in solA2v5 has a slope equal to the fitted chip RY, which asks whether the chain
# derivative -> pede -> AlignParam -> geometry is consistent for RY.
#
# The built-in misAlgJson injection cannot test it: it is ITS3-only (6 sensors) and it reuses the fit's own
# derivative chain, so a sign/pivot error in that chain would cancel. Here the misalignment is injected in the
# GEOMETRY (macro/injectChipRY.C), the data are untouched.
#
# Cases, both started from the geometry of the solution under test (ClosureBase/ITS_alignment.root):
#   ctl : no injection. Self-consistent chain => the fit returns chip RY ~ 0 (the sawtooth must not come back).
#         A fit returning ~ -(its previous RY) means a sign error, ~ same RY again means RY is not applied.
#   inj : IB chip RY injected (+600, -600, +300 urad per layer, + 150 urad gaussian per chip).
#         Consistent chain => fitted RY = -injected (slope -1 in chipRYSummary.py).
#
# Usage (nothing is run until you call it; stages 1+3 are the usual procAll.sh ones):
#   ./closure_chipRY.sh ctl | inj | summary
#   ClosureWork=/data0/devAlg/tests/closureRY ClosureBase=/data0/devAlg/tests/solA2v5 ./closure_chipRY.sh inj
# Run it in the O2 + Millepede-II environment (alienv enter O2PDPSuite/latest Millepede-II/latest).
#
# ASSUMPTIONS to check against how solA2v5 was produced:
#  - ALGConfString below reproduces its options (dofConfigJson = ITS_RB_v5.json, procAll.sh defaults otherwise);
#  - one TF (the procAll.sh default ALGDataDir) is enough for the layer-mean RY (12*9...20*9 chips per layer);
#    set ALGMaxTF / ALGDataDir for more;
#  - the initial alignment is picked from <case>/ITS/Calib/Align/snapshot.root by --condition-remap:
#    check "Building MP2AlignParams for detector ITS on top of initial alignment" in the stage 3 log.
source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

set -e
CASE=${1:?usage: $0 ctl|inj|summary}
: ${Repo:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # Detectors/Align of the O2 source tree
: ${ClosureBase:=/data0/devAlg/tests/solA2v5}
: ${ClosureWork:=/data0/devAlg/tests/closureRY}
: ${ALGConfig:=$Repo/doc/ITS_RB_v5.json}   # ITS_RB_v6.json for the IB stave-RY variant
: ${ALGConfString:="AlignParams.dofConfigJson=$ALGConfig;AlignParams.maxChi2Ndf=15;AlignParams.useMultiTrackPVConstraint=2;AlignParams.maxTracksPerMultiTrackPV=20;AlignParams.minITSClsTrack=6;AlignParams.MVTimeSlotsJson=/data0/devAlg/data/MV_B0BPBM.json;"}
: ${ALGDataDir:="/data0/devAlg/data/B0"}
: ${ALGDetList:=ITS}
: ${ALGTrackSrc:=ITS,ITS-TPC,ITS-TPC-TRD,ITS-TPC-TRD-TOF,ITS-TPC-TOF}
: ${ALGTimeStamp:=1746914681240}
: ${Lanes:=1}      # lanes and threads of the data-processing stage
: ${Threads:=5}
export ALGDetList ALGTrackSrc ALGTimeStamp
PROC=${O2_ROOT}/share/Detectors/Align/scripts/algwfProc.sh

if [[ $CASE == summary ]]; then
  for c in ctl inj; do
    [[ -f $ClosureWork/$c/result.json ]] || continue
    echo "== $c"
    python3 $Repo/macro/chipRYSummary.py $ClosureWork/$c/result.json $( [[ $c == inj ]] && echo $ClosureWork/inj/injectChipRY.txt )
  done
  exit 0
fi

D=$ClosureWork/$CASE
mkdir -p $D/ITS/Calib/Align
cd $D

# 0. initial geometry of the case
if [[ $CASE == inj ]]; then
  root -l -b -q "$Repo/macro/injectChipRY.C(\"$ClosureBase/ITS_alignment.root\", \"$D\", 6e-4, -6e-4, 3e-4, 1.5e-4)"
  mv ITS/Calib/Align/snapshot.root ./ITS_alignment.root
else
  cp $ClosureBase/ITS_alignment.root ./     #$D/ITS/Calib/Align/snapshot.root
fi

TIMESTAMP="$ALGTimeStamp"  ${O2_ROOT}/share/Detectors/Align/scripts/makeCDB.sh

export ALGConfig ALGConfString
remap="--condition-remap file://$D=ITS/Calib/Align,GLO/Config/GeometryAligned"

# 1. Millepede data + steering
ALGOutType="MilleData,MilleSteer" ALGDataDir=$ALGDataDir ALGMaxTF=20 ALGNLanes=$Lanes ALGNThreads=$Threads ALGRunOpt="-b --run $remap" $PROC | tee stage1.log

# 2. pede, on the data of this case only
cp ../mpSteer.txt ./
###sed -n '1,/CFiles/p' $ClosureBase/mpSteer.txt > mpSteer.txt
ls $D/mp2data.bin >> mpSteer.txt
pede mpSteer.txt | tee pede.log

# 3. result.json (+ ITS_alignment.root) from millepede.res
ALGOutType="MilleRes" ALGDataDir=$ALGDataDir ALGRunOpt="-b --run $remap" $PROC | tee stage3.log

python3 $Repo/macro/chipRYSummary.py result.json $( [[ $CASE == inj ]] && echo injectChipRY.txt )
