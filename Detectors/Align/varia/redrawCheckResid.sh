#!/bin/bash
source ${O2Align_ROOT:-~/alice/O2Align/install}/share/scripts/setenv_align.sh
: ${ResidOutName:=checkResid}
: ${ResidDataB0:=checkResid_LHC25ab_562862}
: ${ResidLabelB0:="pp B0(LHC25ab/562862)"}
: ${ResidDataBP:=checkResid_LHC25ae}
: ${ResidLabelBP:="OO B+(LHC25ae/00564356)"}
: ${ResidDataBM:=checkResid_LHC25ah_564644}
: ${ResidLabelBM:="pp B-(LHC25ah/00564644)"}






echo "ALGPVStat=$ALGPVStat"
echo "OutName=$ResidOutName"
echo "DataB0=$ResidDataB0 LabelB0=$ResidLabelB0"
echo "DataBP=$ResidDataBP LabelBP=$ResidLabelBP"
echo "DataBM=$ResidDataBM LabelBM=$ResidLabelBM"

cmd="o2-check-resid-workfow --draw-external-only --postproc-external-only --configKeyValues \
\"checkresid.outname=${ResidOutName}_PV${ALGPVStat};\
checkresid.savePostprocessed=true;\
checkresid.ext_hm_list=\
/data0/devAlg/tests/v10n/${ResidDataBP}_hman_AlgV10n_PV${ALGPVStat}.root,\
/data0/devAlg/tests/v10n/${ResidDataB0}_hman_AlgV10n_PV${ALGPVStat}.root,\
/data0/devAlg/tests/v10n/${ResidDataBM}_hman_AlgV10n_PV${ALGPVStat}.root,\
${ResidDataBP}_hman_AlgRS_PV${ALGPVStat}.root,\
${ResidDataB0}_hman_AlgRS_PV${ALGPVStat}.root,\
${ResidDataBM}_hman_AlgRS_PV${ALGPVStat}.root\
;\
checkresid.ext_leg_list=\
V10n ${ResidLabelBP},V10n ${ResidLabelB0},V10n ${ResidLabelBM},\
MP2 ${ResidLabelBP},MP2 ${ResidLabelB0},MP2 ${ResidLabelBM}\
;\
checkresid.ext_color_list=\
kGreen+2,kBlack,kRed-1,\
kBlue,kRed,kCyan;
checkresid.ext_marker_list=\
20,22,23,\
24,26,27;\
\" -b --run
"

echo "Running $cmd"
eval $cmd
