#!/bin/bash
source ${O2_ROOT}/share/Detectors/Align/scripts/setenv_align.sh

require_env ALGDataList ALGDetList ALGTrackSrc ALGConfig ALGWFScript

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

for inps in $(grep -v '^\s*#' $ALGDataList) ; do
  outs=`echo $inps | sed "s;alien://;;g" | sed "s;\/;_;g"`
  outd="${ALGPrefDir:+$ALGPrefDir/}${ALGOutDir:+$ALGOutDir/}$outs"
  [[ -z $ALGPrefDir && -z $ALGOutDir ]] && outd="./$outd"
  echo "Processing $inps to $outd"
  mkdir -p $outd
  pushd $outd
    if ALGDataDir="$inps" $script ; then
      [[ -f mp2data_0.bin ]] && [[ -n $ALGMergeMilleData  && $ALGMergeMilleData == "1" ]]  && merge mp2data.bin mp2data_*.bin
    else
      echo "Processing of $inps failed"
    fi
  popd
done

exit
