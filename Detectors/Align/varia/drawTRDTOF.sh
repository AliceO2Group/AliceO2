#!/bin/bash

: ${ResidRefDir:="/data0/devAlg/tests/v10n"}
: ${ResidCurDir:=.}
: ${ResidTag:=unb}

root -b -q ${O2_ROOT}/share/Detectors/Align/scripts/TRDTOFResid.C+\(\"./coll_LutPt08ITSSEED/_data0_devAlg_data_B0/debug_alg.root\",\"resTRDTOF_${ResidTag}_b0_hman.root\",\"o2sim_geometry-aligned.root\",0\)
root -b -q ${O2_ROOT}/share/Detectors/Align/scripts/TRDTOFResid.C+\(\"./coll_LutPt08ITSSEED/_data0_devAlg_data_BPlus/debug_alg.root\",\"resTRDTOF_${ResidTag}_bp_hman.root\",\"o2sim_geometry-aligned.root\",0\)
root -b -q ${O2_ROOT}/share/Detectors/Align/scripts/TRDTOFResid.C+\(\"./coll_LutPt08ITSSEED/_data0_devAlg_data_BMinus/debug_alg.root\",\"resTRDTOF_${ResidTag}_bm_hman.root\",\"o2sim_geometry-aligned.root\",0\)


root -l -b -q ${O2_ROOT}/share/Detectors/Align/scripts/TRDTOFResid.C+ -e drawTRDTOFResid\(\
\""checkresid.ext_hm_list=\
${ResidRefDir}/resTRDTOF_${ResidTag}_b0_hman.root,${ResidRefDir}/resTRDTOF_${ResidTag}_bp_hman.root,${ResidRefDir}/resTRDTOF_${ResidTag}_bm_hman.root,\
${ResidCurDir}/resTRDTOF_${ResidTag}_b0_hman.root,${ResidCurDir}/resTRDTOF_${ResidTag}_bp_hman.root,${ResidCurDir}/resTRDTOF_${ResidTag}_bm_hman.root;\
checkresid.ext_leg_list=\
v10n B0,v10n B+,v10n B-,\
mp2b B0,mp2b B+,mp2b B-;\
checkresid.ext_color_list=\
kBlack,kGreen+2,kYellow+2,\
kRed,kBlue,kViolet;\
checkresid.ext_marker_list=\
20,21,22,\
24,25,26;"\",\
\""cmp_${ResidTag}.pdf"\"\)
