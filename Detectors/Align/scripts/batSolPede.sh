#!/bin/bash
source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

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
  popd
}

# set here e.g. ALGStartGeom
#: ${ALGStartGeom:="/data0/devAlg/tests/best/IBEdge/"}

# e.g. to create a folder with the pede solution and objects corresponding to config json and particular MP steering file, run:
# runProc /data0/devAlg/tests/solPbHBA0v2b ALGConfig=$O2_SRC/Detectors/Align/doc/ITS_RB_HBonly_v2b.json ALGMPSteer=/data0/devAlg/tests/mpSteerPbMP2.txt
