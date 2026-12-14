#!/bin/bash
#source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

#helper script to facilitate a full single iteration with new json config over existing mille data.

runProc() # args: destDir var=value [var=value ...]
{
  if [[ $# -lt 2 ]]; then
    echo "runProc expects arguments: <destDir> <var=value> [<var=value> ...]"
    exit 1
  fi
  local destDir=$1
  shift
  for assignment in "$@"; do
    if [[ ! $assignment =~ ^[a-zA-Z_][a-zA-Z0-9_]*=.*$ ]]; then
      echo "runProc expects variable assignments in the form <var>=<value>: $assignment"
      exit 1
    fi
  done
  echo "Running alignment with assignments $* in dir. $destDir"
  [[ ! -d $destDir ]] && mkdir $destDir
  pushd $destDir
  env "$@" ${O2_ROOT}/share/Detectors/Align/scripts/solPede.sh >& procSol.log

  ${WDIR}/produceMilleDebug.sh
  # fill debug res histos and compare to ref
  REF=${WDIR}/CDBIni ALGResType=0 ${WDIR}/mkMFTResid.sh
  REF=${WDIR}/CDBIni ALGResType=1 ${WDIR}/mkMFTResid.sh


  popd
}

WDIR="/data1/mftAlg"

export ALGTimeStamp=${ALGTimeStamp:-1772978952035}
export ALGDetList=${ALGDetList:-"MFT"}

# set here e.g. ALGStartGeom
export ALGStartGeom=${ALGStartGeom:-"$WDIR/CDBIni"}

# e.g. to create a folder with the pede solution and objects corresponding to config json and particular MP steering file, run:

#runProc $WDIR/solA0V0 ALGConfig=$WDIR/MFT_RB_iter1.json ALGMPSteer=$WDIR/mpSteerV0.txt
#runProc $WDIR/solA2V0 ALGConfig=$WDIR/MFT_RB_iter2.json ALGMPSteer=$WDIR/mpSteerV0.txt
#runProc $WDIR/solA3V0 ALGConfig=$WDIR/MFT_RB_iter3.json ALGMPSteer=$WDIR/mpSteerV0.txt # bad, inconsistency
#runProc $WDIR/solA4V0 ALGConfig=$WDIR/MFT_RB_iter4.json ALGMPSteer=$WDIR/mpSteerV0.txt # same residuals as iter2, half TY +-339 um
#runProc $WDIR/solA5V0 ALGConfig=$WDIR/MFT_RB_iter5.json ALGMPSteer=$WDIR/mpSteerV0.txt # best dr, but zScaling -2.4 mm unconstrained
#runProc $WDIR/solA6V0 ALGConfig=$WDIR/MFT_RB_iter6.json ALGMPSteer=$WDIR/mpSteerV0.txt # fully conditioned, but ladder TZ is the wrong model
#runProc $WDIR/solA7V0 ALGConfig=$WDIR/MFT_RB_iter7.json ALGMPSteer=$WDIR/mpSteerV0.txt # best so far; 1/tgL field is chip-level
#runProc $WDIR/solA8V0 ALGConfig=$WDIR/MFT_RB_iter8.json ALGMPSteer=$WDIR/mpSteerV1.txt  # inversion -> fullMINRES-QLP; per-chip mean dr 1.54 um
##runProc $WDIR/solA9V0 ALGConfig=$WDIR/MFT_RB_iter9.json ALGMPSteer=$WDIR/mpSteerV1.txt  # 3687 params, same fullMINRES-QLP
#runProc $WDIR/solA8V1 ALGConfig=$WDIR/MFT_RB_iter8.json ALGMPSteer=$WDIR/mpSteerV0.txt  # inversion
#runProc $WDIR/solA8V2 ALGConfig=$WDIR/MFT_RB_iter8.json ALGMPSteer=$WDIR/mpSteerV2.txt
#runProc $WDIR/solA8pingV2 ALGConfig=$WDIR/MFT_RB_iter8pin.json ALGMPSteer=$WDIR/mpSteerV1.txt  # diagnostic: pinning the level-0 TZ raised chi2 by 10711, so pede was right
# iteration 10: the first configuration with a rotation free below level 0. The injection response test
# calibrated both residual estimators at ~1 for a ladder dz, yet they see the real per-ladder structure at
# 47.6 and 107.1 um -- so it is not a dz, and a ladder in-plane tilt is the shape that fits every property
# it has. 3311 free parameters (2751 + 2 x 280), ~20 constraint equations more than iteration 8.
#runProc $WDIR/solA10V0 ALGConfig=$WDIR/MFT_RB_iter10.json ALGMPSteer=$WDIR/mpSteerV1.txt  # chi2 -2.4e6 but RX ran to 6.2 deg and ladder TZ to 2.5 mm
# iteration 11: the same rotations, bounded by a 200 urad prior (its own rule: a measurement rule may
# carry no rigidBody). Iteration 10 showed the data want the freedom and the geometry does not constrain
# it; the prior separates the two, exactly as the 50 um half TY prior did. Same 3311 free parameters,
# 560 priors added to mp2con.txt.
#runProc $WDIR/solA11V0 ALGConfig=$WDIR/MFT_RB_iter11.json ALGMPSteer=$WDIR/mpSteerV1.txt  # chi2 gain survives, but RX/RY land 16-21 sigma outside the 200 urad prior and the panels do not move
#runProc $WDIR/solA12V0 ALGConfig=$WDIR/MFT_RB_iter12.json ALGMPSteer=$WDIR/mpSteerV1.txt
##runProc $WDIR/solA13V0 ALGConfig=$WDIR/MFT_RB_iter13.json ALGMPSteer=$WDIR/mpSteerV1.txt    # so far best candidate but assumes relatively large (normal to chip plane) corrections per chip
##runProc $WDIR/solA13bV0 ALGConfig=$WDIR/MFT_RB_iter13b.json ALGMPSteer=$WDIR/mpSteerV1.txt  # so far best candidate
#runProc $WDIR/solA13bV0BP ALGConfig=$WDIR/MFT_RB_iter13b.json ALGMPSteer=$WDIR/mpSteerV1BP.txt  #
#runProc $WDIR/solA13bV1BPB0 ALGConfig=$WDIR/MFT_RB_iter13b.json ALGMPSteer=$WDIR/mpSteerV1_BPlBis_B0Bis.txt
#runProc $WDIR/solA13V1BPB0 ALGConfig=$WDIR/MFT_RB_iter13.json ALGMPSteer=$WDIR/mpSteerV1_BPlBis_B0Bis.txt
#runProc $WDIR/solA13bV1BP ALGConfig=$WDIR/MFT_RB_iter13b.json ALGMPSteer=$WDIR/mpSteerV1_BPlBis.txt
runProc $WDIR/solA13bV2BPB0NV ALGConfig=$WDIR/MFT_RB_iter13b.json ALGMPSteer=$WDIR/mpSteerV1_BPlBis_B0BisNoPV.txt # best solution for field on data
