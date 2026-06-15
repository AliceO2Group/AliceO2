#!/bin/bash


[[ -z $DESTCDB ]] && DESTCDB="."
[[ -z $ALGDIR ]] && ALGDIR="."
DESTCDB=`realpath $DESTCDB`
ALGDIR=`realpath $ALGDIR`

echo "Source alignment dir: $ALGDIR"
echo "Destination CCDB dir: $DESTCDB"

REMAPCRE=""

for det in ITS TPC TRD TOF MFT MCH ; do
  algName="${ALGDIR}/${det}_alignment.root"
  if [[ -f "$algName" ]] ; then
     [[ ! -d ${DESTCDB}/$det/Calib/Align ]] && mkdir -p ${DESTCDB}/${det}/Calib/Align
     cp $algName ${DESTCDB}/${det}/Calib/Align/snapshot.root
     echo "Copied $algName to ${DESTCDB}/${det}/Calib/Align/snapshot.root"
  fi
  if [[ -f ${DESTCDB}/${det}/Calib/Align/snapshot.root ]] ; then
    echo "Adding ${DESTCDB}/${det}/Calib/Align to REMAPCRE"
    [[ "0$REMAPCRE" != "0" ]] && REMAPCRE+=","
    REMAPCRE+="${det}/Calib/Align"
  fi
done

if [[ "0$REMAPCRE" != "0" ]] ; then
  REMAPCRE="--condition-remap file://${DESTCDB}=${REMAPCRE}"
  echo "Remapping CCDB for o2-create-aligned-geometry-workflowto $REMAPCRE"
else
  echo "No <det>_alignment.root file was found in the $ALGDIR"
  exit 1  
fi

if [[ -z $TIMESTAMP ]] ; then
  TIMESTAMP=$(($(date +%s%N)/1000000))
  echo "Timestamp for CCDB was not provided, set to now = $TIMESTAMP"
else
  echo "Using provided CCDB Timestamp $TIMESTAMP"
fi

[[ -f o2sim_geometry-aligned.root ]] && rm o2sim_geometry-aligned.root
o2-create-aligned-geometry-workflow -b --run $REMAPCRE --condition-timestamp $TIMESTAMP

[[ ! -f o2sim_geometry-aligned.root ]] && { echo "failed to create aligned geometry" ; exit 1; }
[[ ! -d ${DESTCDB}/GLO/Config/GeometryAligned ]] && mkdir -p ${DESTCDB}/GLO/Config/GeometryAligned
cp o2sim_geometry-aligned.root ${DESTCDB}/GLO/Config/GeometryAligned/snapshot.root

[[ ! -f its_GeometryTGeo.root ]] && { echo "failed to create its_GeometryTGeo.root" ; exit 1; }
[[ ! -d ${DESTCDB}/ITS/Config/Geometry ]] && mkdir -p ${DESTCDB}/ITS/Config/Geometry
cp its_GeometryTGeo.root  ${DESTCDB}/ITS/Config/Geometry/snapshot.root

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
root -b -q $SCRIPT_DIR/algDump.C+\(\"o2sim_geometry-aligned.root\"\)


