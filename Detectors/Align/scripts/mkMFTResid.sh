#!/bin/bash
# Fill the MFT residual HistoManagers (Detectors/Align/scripts/MFTResid.C) from the debug trees produced by
# produceMilleDebug.sh in the local milleDebug/mille_B0 and milleDebug/mille_BPlus folders: run it from the
# same directory as produceMilleDebug.sh (e.g. /data1/mftAlg/solA0V0). For every sample it writes the list of
# the debug trees found (resMFT_<smp>.list) and the manager resMFT_<smp>_<ResType>_hman.root in the current
# directory.
# Usage: /data1/mftAlg/mkMFTResid.sh [B0|BPlus ...]      (default: both)
# Env:
#   ALGResType : 0 = dPre, 1 = dUnb (default), 2 = dFit
#   ALGGeom    : geometry file; default ./o2sim_geometry-aligned.root if it is there, otherwise the CCDB default
#   ALGSrc     : the Align module of the O2 source tree (the macro and the headers are taken from it)
#   ALGMacro   : MFTResid.C to use, overrides ALGSrc
#   ALGTrkSel  : 0 = all tracks (default), 1 = only those with a vertex point, 2 = only those without; adds Vtx / NoVtx to the names
#   ALGResOpt  : extra positional arguments of MFTResid(), appended after resType, e.g. ",2,5,36,100,0.1" (the
#                1st is resFrame: 0 the radial/azimuthal components only, 1 the global dX, dY only, 2 both; see
#                the header of MFTResid.C for the order)

BASE=/data1/mftAlg
SRC=${ALGSrc:-/home/shahoian/alice/O2/Detectors/Align}
MACRO=${ALGMacro:-$SRC/scripts/MFTResid.C}
if [[ ! -f $MACRO ]]; then
  MACRO=${O2_ROOT}/share/Detectors/Align/scripts/MFTResid.C
fi
if [[ ! -f $MACRO ]]; then
  echo "MFTResid.C not found (ALGSrc=$SRC), set ALGMacro"
  exit 1
fi
# the headers of the source tree must come first: an installed standalone O2Align may shadow them
export ROOT_INCLUDE_PATH=$SRC/include:$ROOT_INCLUDE_PATH

RESTYPE=${ALGResType:-1}
RESNAME=(Pre Unb Fit)
RNAME=${RESNAME[$RESTYPE]}
if [[ -z $RNAME ]]; then
  echo "ALGResType must be 0 (dPre), 1 (dUnb) or 2 (dFit)"
  exit 1
fi

# ALGTrkSel : 1 = only the tracks with a vertex point, 2 = only those without (default 0 = all). The managers and the pdf
#             get the suffix Vtx / NoVtx after the residual type, so they live next to the all-track ones. Not with ALGResOpt.
TRKSEL=${ALGTrkSel:-0}
if [[ $TRKSEL != 0 ]]; then
  if [[ -n $ALGResOpt ]]; then
    echo "ALGTrkSel and ALGResOpt cannot be combined"
    exit 1
  fi
  TRKNAME=("" Vtx NoVtx)
  [[ -z ${TRKNAME[$TRKSEL]} ]] && { echo "ALGTrkSel must be 0, 1 or 2"; exit 1; }
  RNAME=${RNAME}${TRKNAME[$TRKSEL]}
  # the defaults of MFTResid() up to trkSel, its last argument
  ALGResOpt=",2,5,36,100,0.1,2.,100,0.006,3,100,true,-1,10,1.f,15.f,0,$TRKSEL"
fi

GEOM=${ALGGeom:-}
if [[ -z $GEOM && -f $(pwd)/o2sim_geometry-aligned.root ]]; then
  GEOM=$(pwd)/o2sim_geometry-aligned.root
fi

samples=("$@")
[[ ${#samples[@]} -eq 0 ]] && samples=(B0 BPlus)

for smp in "${samples[@]}"; do
  dir=milleDebug/mille_$smp
  if [[ ! -d $dir ]]; then
    echo "No $dir in $(pwd), run produceMilleDebug.sh first"
    exit 1
  fi
  lst=resMFT_$smp.list
  find $dir -name 'debug_alg*.root' | sort > $lst
  nfl=$(wc -l < $lst)
  if [[ $nfl -eq 0 ]]; then
    echo "No debug_alg*.root under $dir"
    exit 1
  fi
  out=milleDebug/resMFT_${smp}_${RNAME}_hman.root
  echo "Filling $out from $nfl debug tree(s) of $dir (resType $RESTYPE = d$RNAME, geometry ${GEOM:-default})"
  root -b -q -l "${MACRO}+(\"$lst\",\"$out\",\"$GEOM\",$RESTYPE${ALGResOpt})" || exit 1
done

# Overlay the new local managers with the reference ones of a previous solution, e.g. of /data1/mftAlg/solA0V0.
# Uncomment and adjust REF (and the residual type) to get a pdf comparing the two, as in the pages described in
# the header of MFTResid.C. The keys are those of `o2-check-resid-workfow --draw-external-only`.
#
# REF=/data1/mftAlg/solA0V0/milleDebug
# for smp in B0 BPlus; do
#   root -b -q -l "${MACRO}+" -e "drawMFTResid(\"checkresid.ext_hm_list=resMFT_${smp}_${RNAME}_hman.root,$REF/resMFT_${smp}_${RNAME}_hman.root;checkresid.ext_leg_list=new,ref;checkresid.ext_color_list=kBlack,kRed;checkresid.ext_marker_list=20,24;\",\"mftres_${smp}_vs_ref.pdf\")"
# done
#
# ... or the four managers (both samples, new and reference) on the same pages:
#
if [[ -n $REF ]] ; then
    root -b -q -l "${MACRO}+" -e "drawMFTResid(\"checkresid.ext_hm_list=\
${REF}/milleDebug/resMFT_B0_${RNAME}_hman.root,${REF}/milleDebug/resMFT_BPlus_${RNAME}_hman.root,\
milleDebug/resMFT_B0_${RNAME}_hman.root,milleDebug/resMFT_BPlus_${RNAME}_hman.root;\
checkresid.ext_leg_list=B0 ref,BPlus ref,B0,BPlus;\
checkresid.ext_color_list=kBlack,kGreen+2, kBlue,kRed;checkresid.ext_marker_list=20,20,24,24;\",\"mftres_${RNAME}_vs_ref.pdf\")"
fi
#
