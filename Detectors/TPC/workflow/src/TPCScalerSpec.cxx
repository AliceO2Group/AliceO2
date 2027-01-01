// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file TPCScalerSpec.cxx
/// \brief device for providing tpc scaler per TF
/// \author Matthias Kleiner <mkleiner@ikf.uni-frankfurt.de>
/// \date Nov 4, 2023

#include "Framework/Task.h"
#include "Framework/Logger.h"
#include "Framework/DataProcessorSpec.h"
#include "Framework/CCDBParamSpec.h"
#include "Framework/ConfigParamRegistry.h"
#include "TPCBaseRecSim/CDBInterface.h"
#include "DetectorsBase/GRPGeomHelper.h"
#include "TPCCalibration/TPCScaler.h"
#include "TPCCalibration/TPCMShapeCorrection.h"
#include "TTree.h"
#include "TPCCalibration/TPCFastSpaceChargeCorrectionHelper.h"
#include "TPCSpaceCharge/SpaceCharge.h"
#include "CommonUtils/TreeStreamRedirector.h"
#include "TPCCalibration/CorrectionMapsLoader.h"
#include "TPCCalibration/VDriftHelper.h"

using namespace o2::framework;

namespace o2
{
namespace tpc
{

class TPCScalerSpec : public Task
{
 public:
  TPCScalerSpec(std::shared_ptr<o2::base::GRPGeomRequest> req, const o2::tpc::CorrectionMapsGloOpts& sclOpts, bool enableIDCs, bool enableMShape) : mCCDBRequest(req), mEnableIDCs(enableIDCs), mEnableMShape(enableMShape), mGlobOpts(sclOpts)
  {
    mTPCCorrMapsLoader.setLumiScaleType(sclOpts.lumiType);
    mTPCCorrMapsLoader.setLumiScaleMode(sclOpts.lumiMode);
    mTPCCorrMapsLoader.setCheckCTPIDCConsistency(sclOpts.checkCTPIDCconsistency);
    mTPCCorrMapsLoader.enableSecEdgeFlucCorrection(sclOpts.enableSecEdgeFlucCorrection);
  };

  void init(framework::InitContext& ic) final
  {
    o2::base::GRPGeomHelper::instance().setRequest(mCCDBRequest);
    mIonDriftTimeMS = ic.options().get<float>("ion-drift-time");
    mMaxTimeWeightsMS = ic.options().get<float>("max-time-for-weights");
    mMShapeScalingFac = ic.options().get<float>("m-shape-scaling-factor");
    mEnableWeights = !(ic.options().get<bool>("disableWeights"));
    const bool enableStreamer = ic.options().get<bool>("enableStreamer");
    const int mshapeThreads = ic.options().get<int>("n-threads");
    mKnotsYMshape = ic.options().get<int>("n-knots-y");
    mKnotsZMshape = ic.options().get<int>("n-knots-z");
    TPCFastSpaceChargeCorrectionHelper::instance()->setNthreads(mshapeThreads);
    o2::tpc::SpaceCharge<double>::setNThreads(mshapeThreads);

    if (enableStreamer) {
      mStreamer = std::make_unique<o2::utils::TreeStreamRedirector>("M_Shape.root", "recreate");
    }
    mTPCCorrMapsLoader.init(ic, mEnableIDCs);
  }

  void endOfStream(EndOfStreamContext& eos) final
  {
    if (mStreamer) {
      mStreamer->Close();
    }
  }

  void run(ProcessingContext& pc) final
  {
    o2::base::GRPGeomHelper::instance().checkUpdates(pc);
    mTPCVDriftHelper.extractCCDBInputs(pc);
    if (mTPCVDriftHelper.isUpdated()) {
      mTPCVDriftHelper.acknowledgeUpdate();
    }

    if (mEnableIDCs && pc.inputs().isValid("tpcscaler")) {
      pc.inputs().get<TTree*>("tpcscaler");
    }

    if (mEnableWeights && mEnableIDCs) {
      if (pc.inputs().isValid("tpcscalerw")) {
        pc.inputs().get<TPCScalerWeights*>("tpcscalerw");
      }
    }
    if (mEnableMShape && pc.inputs().isValid("mshape")) {
      pc.inputs().get<TTree*>("mshape");
    }

    const auto orbitResetTimeMS = o2::base::GRPGeomHelper::instance().getOrbitResetTimeMS();
    const auto firstTFOrbit = pc.services().get<o2::framework::TimingInfo>().firstTForbit;
    const double timestamp = orbitResetTimeMS + firstTFOrbit * o2::constants::lhc::LHCOrbitMUS * 0.001;
    int currRun = pc.services().get<o2::framework::TimingInfo>().runNumber;
    if (mEnableMShape) {
      static int runWarningMS = -1;
      if ((mMShapeTPCScaler.getRun() != -1) && currRun != mMShapeTPCScaler.getRun() && runWarningMS != currRun) {
        LOGP(alarm, "Run number {} of processed data and run number {} of loaded TPC M-shape scaler doesnt match!", pc.services().get<o2::framework::TimingInfo>().runNumber, mMShapeTPCScaler.getRun());
        runWarningMS = currRun;
      }

      const auto& boundaryPotential = mMShapeTPCScaler.getBoundaryPotential(timestamp);
      if (!boundaryPotential.mPotential.empty()) {
        LOGP(info, "Calculating M-shape correction from input boundary potential");
        const Side side = Side::A;
        o2::tpc::SpaceCharge<double> sc = o2::tpc::SpaceCharge<double>(mMShapeTPCScaler.getMShapes().mBField, mMShapeTPCScaler.getMShapes().mZ, mMShapeTPCScaler.getMShapes().mR, mMShapeTPCScaler.getMShapes().mPhi);
        for (int iz = 0; iz < mMShapeTPCScaler.getMShapes().mZ; ++iz) {
          for (int iphi = 0; iphi < mMShapeTPCScaler.getMShapes().mPhi; ++iphi) {
            const float pot = mMShapeScalingFac * boundaryPotential.mPotential[iz];
            sc.setPotential(iz, 0, iphi, side, pot);
          }
        }

        sc.poissonSolver(side);
        sc.calcEField(side);
        sc.calcGlobalCorrections(sc.getElectricFieldsInterpolator(side));

        std::function<void(int, double, double, double, double&, double&, double&)> getCorrections = [&sc = sc](const int roc, double x, double y, double z, double& dx, double& dy, double& dz) {
          Side side = roc < 18 ? Side::A : Side::C;
          if (side == Side::C) {
            dx = 0;
            dy = 0;
            dz = 0;
          } else {
            sc.getCorrections(x, y, z, side, dx, dy, dz);
          }
        };

        std::unique_ptr<TPCFastSpaceChargeCorrection> spCorrection = TPCFastSpaceChargeCorrectionHelper::instance()->createFromGlobalCorrection(getCorrections, mKnotsYMshape, mKnotsZMshape);
        std::unique_ptr<TPCFastTransform> fastTransform(TPCFastTransformHelperO2::instance()->create(0, *spCorrection));
        mTPCCorrMapsLoader.setCorrMapMShape(std::move(fastTransform));
      } else {
        // no M-shape for this TF: remove the map of a previous TF, otherwise it would be added to the final map again
        mTPCCorrMapsLoader.setCorrMapMShape(nullptr);
      }

      if (mStreamer) {
        (*mStreamer) << "treeMShape"
                     << "firstTFOrbit=" << firstTFOrbit
                     << "timestamp=" << timestamp
                     << "boundaryPotential=" << boundaryPotential
                     << "mMShapeScalingFac=" << mMShapeScalingFac
                     << "\n";
      }
    }

    float tpcScaler = -1.f;
    if (mEnableIDCs) {
      static int runWarningIDC = -1;
      if (pc.services().get<o2::framework::TimingInfo>().runNumber != mTPCScaler.getRun() && runWarningIDC != currRun) {
        LOGP(alarm, "Run number {} of processed data and run number {} of loaded TPC scaler doesnt match!", pc.services().get<o2::framework::TimingInfo>().runNumber, mTPCScaler.getRun());
        runWarningIDC = currRun;
      }
      float scalerA = mTPCScaler.getMeanScaler(timestamp, o2::tpc::Side::A);
      float scalerC = mTPCScaler.getMeanScaler(timestamp, o2::tpc::Side::C);
      float meanScaler = (scalerA + scalerC) / 2;
      tpcScaler = meanScaler;
      if (mStreamer) {
        (*mStreamer) << "treeIDC"
                     << "scalerA=" << scalerA
                     << "scalerC=" << scalerC
                     << "firstTFOrbit=" << firstTFOrbit
                     << "timestamp=" << timestamp
                     << "\n";
      }
    }
    // check for Maps update
    mTPCCorrMapsLoader.extractCCDBInputs(pc, tpcScaler);
    updateScalesDriftLength(timestamp, tpcScaler);

    if (mGlobOpts.requestCTPLumi) {
      const float lumiCTP = mTPCCorrMapsLoader.getInstLumiCTP();
      // if CTP lumi was notrequest - defualt of 0 is published, otherwise the value is scaled with the provided factor
      LOGP(info, "Publishing CTP Lumi: {} for timestamp: {}, firstTFOrbit: {}", lumiCTP, timestamp, firstTFOrbit);
      pc.outputs().snapshot(Output{header::gDataOriginCTP, "LUMICTP"}, lumiCTP);
    }

    buildMap(pc, timestamp);
  }

  /// scaling factors of the derivative map at the |z| nodes of the scaler weights. Without them, or if the scaling does not use a valid scaler value
  /// (fallback to CTP or to the value stored in the map), there are no nodes and the derivative map is scaled with one factor.
  /// Not used for MC (DerivativeMapMC): the distortions are simulated with one factor
  void updateScalesDriftLength(double timestamp, float tpcScaler)
  {
    mScalesDriftXY = {};
    mScalesDriftZ = {};
    const auto& weights = mTPCScaler.getScalerWeights();
    if (!mEnableIDCs || !(tpcScaler > 0.f) || !weights.hasNodes() || mTPCCorrMapsLoader.getLumiScaleType() != LumiScaleType::TPCScaler || mTPCCorrMapsLoader.getLumiScaleMode() != LumiScaleMode::DerivativeMap) {
      return;
    }
    for (const auto side : {Side::A, Side::C}) {
      for (const auto component : {TPCScalerWeights::XY, TPCScalerWeights::Z}) {
        const auto scalers = mTPCScaler.getMeanScalerNodes(timestamp, side, component);
        if (scalers.empty()) {
          constexpr int MaxWarnings = 20;
          if (mNWarningsDrift < MaxWarnings) {
            ++mNWarningsDrift;
            LOGP(warning, "TPC scalers do not cover the time range of the weights for timestamp {}: scaling the derivative map with one factor{}", timestamp, mNWarningsDrift == MaxWarnings ? ", further messages suppressed" : "");
          }
          mScalesDriftXY = {};
          mScalesDriftZ = {};
          return;
        }
        auto& scales = (component == TPCScalerWeights::XY ? mScalesDriftXY : mScalesDriftZ)[side];
        scales.absZ = weights.mAbsZNodes;
        for (const auto scaler : scalers) {
          scales.scale.emplace_back(mTPCCorrMapsLoader.getLumiScale(scaler));
        }
      }
    }
    const auto& xy = mScalesDriftXY[Side::A];
    const auto& z = mScalesDriftZ[Side::A];
    LOGP(info, "Scaling the derivative map depending on the drift length instead of with one factor: A side at |z| = {} and {} cm: x, y {} and {}, z {} and {}",
         xy.absZ.front(), xy.absZ.back(), xy.scale.front(), xy.scale.back(), z.scale.front(), z.scale.back());
  }

  void buildMap(ProcessingContext& pc, int64_t timestamp)
  {
    const auto lumiMode = mTPCCorrMapsLoader.getLumiScaleMode();
    o2::gpu::TPCFastTransform finalMap;
    std::vector<TPCFastSpaceChargeCorrectionHelper::AdditionalCorrection> additionalCorrections;

    auto uniformScale = [](double s) {
      o2::tpc::TPCFastSpaceChargeCorrectionHelper::SectorScales ss;
      ss.fill(s);
      return ss;
    };

    if (lumiMode == LumiScaleMode::NoCorrection) {
      std::unique_ptr<o2::gpu::TPCFastTransform> dummy(TPCFastTransformHelperO2::instance()->create(0));
      finalMap.cloneFromObject(*dummy, nullptr);
      finalMap.setApplyCorrectionOff();
    } else {
      auto* corrMap = mTPCCorrMapsLoader.getCorrMap();
      const auto* corrMapRef = mTPCCorrMapsLoader.getCorrMapRef();
      finalMap.cloneFromObject(lumiMode == LumiScaleMode::StaticMapOnly && corrMapRef ? *corrMapRef : *corrMap, nullptr);
      finalMap.setApplyCorrectionOn();

      const float lumiScale = mTPCCorrMapsLoader.getLumiScale();

      // if standard scaling is used: map(lumi) = (mean_map - ref_map) * lumiScale + ref_map
      // lumiScale == 0 means no scaling (e.g. lumi-type 0): keep the mean map alone instead of collapsing it to the reference map,
      // as TPCFastTransform does when it applies the reference map on the fly (only for scale > 0)
      if (lumiMode == LumiScaleMode::Linear && lumiScale > 0.f) {
        const std::vector<std::pair<const o2::gpu::TPCFastSpaceChargeCorrection*, double>> step0{{&(corrMapRef->getCorrection()), -1.f}};
        // finalMap = (mean_map - finalMap)
        TPCFastSpaceChargeCorrectionHelper::instance()->addCorrections(finalMap.getCorrection(), 1., step0);

        // finalMap = finalMap * lumiScale + ref_map
        const std::vector<std::pair<const o2::gpu::TPCFastSpaceChargeCorrection*, double>> step1{{&(corrMapRef->getCorrection()), 1.}};
        TPCFastSpaceChargeCorrectionHelper::instance()->addCorrections(finalMap.getCorrection(), lumiScale, step1);

      } else if (lumiMode == LumiScaleMode::DerivativeMap || lumiMode == LumiScaleMode::DerivativeMapMC) {
        const bool useScalesDrift = !mScalesDriftXY[Side::A].absZ.empty();
        auto& derivative = additionalCorrections.emplace_back(&(corrMapRef->getCorrection()), uniformScale(useScalesDrift ? 1. : lumiScale));
        derivative.zScalesXY = mScalesDriftXY;
        derivative.zScalesZ = mScalesDriftZ;
      }

      // if mshape map valid
      if (!mTPCCorrMapsLoader.isCorrMapMShapeDummy()) {
        LOGP(info, "Adding M-shape correction to the final map with scaling factor {}", mMShapeScalingFac);
        additionalCorrections.emplace_back(&(mTPCCorrMapsLoader.getCorrMapMShape()->getCorrection()), uniformScale(1.));
      }

      // --- sector-edge fluctuation correction ---
      if (mTPCCorrMapsLoader.applySecEdgeFlucCorrection()) {
        LOGP(info, "Checking for sector edge fluctuation");
        const int currRun = pc.services().get<o2::framework::TimingInfo>().runNumber;
        const auto activeSectors = mTPCCorrMapsLoader.getSectorEdgeFlucInfo().getSectorsAtTime(currRun, static_cast<long>(timestamp));
        if (!activeSectors.empty()) {
          LOGP(info, "Adding edge-sector correction of the upper sector edges for {} active sector(s)", activeSectors.size());
          o2::tpc::TPCFastSpaceChargeCorrectionHelper::SectorScales sectorScales{};
          for (const auto& [sector, scale] : activeSectors) {
            sectorScales[sector] = static_cast<double>(scale);
          }
          additionalCorrections.emplace_back(&mTPCCorrMapsLoader.getCorrMapSecEdgeFluc()->getCorrection(), sectorScales);
        }
        // second map: deltas at the sectors' lower edges, with their own per-sector scales
        const auto activeSectorsLower = mTPCCorrMapsLoader.getSectorEdgeFlucInfo().getSectorsAtTime(currRun, static_cast<long>(timestamp), true);
        if (!activeSectorsLower.empty()) {
          LOGP(info, "Adding edge-sector correction of the lower sector edges for {} active sector(s)", activeSectorsLower.size());
          o2::tpc::TPCFastSpaceChargeCorrectionHelper::SectorScales sectorScalesLower{};
          for (const auto& [sector, scale] : activeSectorsLower) {
            sectorScalesLower[sector] = static_cast<double>(scale);
          }
          additionalCorrections.emplace_back(&mTPCCorrMapsLoader.getCorrMapSecEdgeFlucLower()->getCorrection(), sectorScalesLower);
        }
      }

      if (!additionalCorrections.empty()) {
        TPCFastSpaceChargeCorrectionHelper::instance()->addCorrections(finalMap.getCorrection(), uniformScale(1.), additionalCorrections);
      }
    }

    Output corrMapOutput{header::gDataOriginTPC, "TPCCORRMAP", 0};
    auto outputBuffer = o2::pmr::vector<char>(pc.outputs().getMemoryResource(corrMapOutput));
    outputBuffer.resize(TPCFastTransformPOD::estimateSize(finalMap.getCorrection()));
    auto* pod = TPCFastTransformPOD::create(outputBuffer.data(), outputBuffer.size(), finalMap);
    const auto& vd = mTPCVDriftHelper.getVDriftObject();
    o2::tpc::TPCFastTransformHelperO2::instance()->updateCalibration(*pod, 0, vd.corrFact, vd.refVDrift, vd.getTimeOffset());
    pc.outputs().adoptContainer(corrMapOutput, std::move(outputBuffer));
  }

  void finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj) final
  {
    o2::base::GRPGeomHelper::instance().finaliseCCDB(matcher, obj);
    mTPCVDriftHelper.accountCCDBInputs(matcher, obj);
    if (matcher == ConcreteDataMatcher(o2::header::gDataOriginTPC, "TPCSCALERCCDB", 0)) {
      LOGP(info, "Updating TPC scaler");
      mTPCScaler.setFromTree(*((TTree*)obj));
      if (mIonDriftTimeMS > 0) {
        LOGP(info, "Setting ion drift time to: {}", mIonDriftTimeMS);
        mTPCScaler.setIonDriftTimeMS(mIonDriftTimeMS);
      }
      if (mScalerWeights.isValid()) {
        LOGP(info, "Setting TPC scaler weights");
        mTPCScaler.setScalerWeights(mScalerWeights);
        mTPCScaler.useWeights(true);
        if (mIonDriftTimeMS == -1) {
          overWriteIntegrationTime();
        }
      }
    }
    if (matcher == ConcreteDataMatcher(o2::header::gDataOriginTPC, "TPCSCALERWCCDB", 0)) {
      mScalerWeights = *(TPCScalerWeights*)obj;
      LOGP(info, "Updating TPC scaler weights{}", mScalerWeights.hasNodes() ? fmt::format(", with weights depending on the drift length for {} |z| nodes", mScalerWeights.getNNodes()) : "");
      if (!mScalerWeights.mAbsZNodes.empty() && !mScalerWeights.hasNodes()) {
        LOGP(alarm, "The TPC scaler weights depending on the drift length are not consistent and are not used");
      }
      mTPCScaler.setScalerWeights(mScalerWeights);
      mTPCScaler.useWeights(true);
      // in case ion drift time is not specified it is overwritten by the value in the weight object
      if (mIonDriftTimeMS == -1) {
        overWriteIntegrationTime();
      }
    }
    if (matcher == ConcreteDataMatcher(o2::header::gDataOriginTPC, "MSHAPEPOTCCDB", 0)) {
      LOGP(info, "Updating M-shape TPC scaler");
      mMShapeTPCScaler.setFromTree(*((TTree*)obj));
      if (mMShapeTPCScaler.getRun() == -1) {
        LOGP(info, "Loaded default M-Shape correction object from CCDB");
      }
    }
    if (mTPCCorrMapsLoader.accountCCDBInputs(matcher, obj)) {
      return;
    }
  }

 private:
  std::shared_ptr<o2::base::GRPGeomRequest> mCCDBRequest;     ///< info for CCDB request
  const bool mEnableIDCs{true};                               ///< enable IDCs
  const bool mEnableMShape{false};                            ///< enable v shape scalers
  const o2::tpc::CorrectionMapsGloOpts mGlobOpts;             ///< global options for the correction map loader, needed to decide which maps to load from CCDB
  bool mEnableWeights{false};                                 ///< use weights for TPC scalers
  TPCScalerWeights mScalerWeights{};                          ///< scaler weights
  float mIonDriftTimeMS{-1};                                  ///< ion drift time
  float mMaxTimeWeightsMS{500};                               ///< maximum integration time when weights are used
  TPCScaler mTPCScaler;                                       ///< tpc scaler
  float mMShapeScalingFac{0};                                 ///< scale m-shape scalers with this value
  TPCMShapeCorrection mMShapeTPCScaler;                       ///< TPC M-shape scalers
  int mKnotsYMshape{4};                                       ///< number of knots used for the spline object for M-Shape distortions
  int mKnotsZMshape{4};                                       ///< number of knots used for the spline object for M-Shape distortions
  std::unique_ptr<o2::utils::TreeStreamRedirector> mStreamer; ///< streamer
  o2::tpc::CorrectionMapsLoader mTPCCorrMapsLoader{};
  o2::tpc::VDriftHelper mTPCVDriftHelper{};                                    ///< helper for v-drift
  std::array<TPCFastSpaceChargeCorrectionHelper::ZScales, 2> mScalesDriftXY{}; ///< scaling factors of the derivative map as function of |z| for the corrections in x and y, for each side (empty: one factor)
  std::array<TPCFastSpaceChargeCorrectionHelper::ZScales, 2> mScalesDriftZ{};  ///< same for the correction in z
  int mNWarningsDrift{0};                                                      ///< number of warnings about scalers which do not cover the weights

  void overWriteIntegrationTime()
  {
    float integrationTime = std::abs(mScalerWeights.mFirstTimeStampMS);
    if (integrationTime <= 0) {
      return;
    }
    if (integrationTime > mMaxTimeWeightsMS) {
      integrationTime = mMaxTimeWeightsMS;
    }
    LOGP(info, "Setting maximum integration time for weights to: {}", integrationTime);
    mTPCScaler.setIonDriftTimeMS(integrationTime);
  }
};

o2::framework::DataProcessorSpec getTPCScalerSpec(const o2::tpc::CorrectionMapsGloOpts& sclOpts)
{
  const bool enableIDCs = sclOpts.lumiType == o2::tpc::LumiScaleType::TPCScaler;
  const bool enableMShape = sclOpts.enableMShapeCorrection;
  std::vector<InputSpec> inputs;
  if (enableIDCs) {
    LOGP(info, "Publishing IDC scalers for space-charge distortion fluctuation correction");
    inputs.emplace_back("tpcscaler", o2::header::gDataOriginTPC, "TPCSCALERCCDB", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalScaler), {}, 1));          // time-dependent
    inputs.emplace_back("tpcscalerw", o2::header::gDataOriginTPC, "TPCSCALERWCCDB", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalScalerWeights), {}, 0)); // non time-dependent
  }
  if (enableMShape) {
    LOGP(info, "Publishing M-shape correction map");
    inputs.emplace_back("mshape", o2::header::gDataOriginTPC, "MSHAPEPOTCCDB", 0, Lifetime::Condition, ccdbParamSpec(o2::tpc::CDBTypeMap.at(o2::tpc::CDBType::CalMShape), {}, 1)); // time-dependent
  }
  auto ccdbRequest = std::make_shared<o2::base::GRPGeomRequest>(true,                           // orbitResetTime
                                                                false,                          // GRPECS=true for nHBF per TF
                                                                false,                          // GRPLHCIF
                                                                false,                          // GRPMagField
                                                                false,                          // askMatLUT
                                                                o2::base::GRPGeomRequest::None, // geometry
                                                                inputs);

  std::vector<OutputSpec> outputs;
  outputs.emplace_back(o2::header::gDataOriginTPC, "TPCCORRMAP", 0, Lifetime::Timeframe);
  if (sclOpts.requestCTPLumi) {
    outputs.emplace_back(o2::header::gDataOriginCTP, "LUMICTP", 0, Lifetime::Timeframe);
  }
  o2::tpc::VDriftHelper::requestCCDBInputs(inputs);
  o2::tpc::CorrectionMapsLoader::requestCCDBInputs(inputs, sclOpts);

  return DataProcessorSpec{
    "tpc-scaler",
    inputs,
    outputs,
    AlgorithmSpec{adaptFromTask<TPCScalerSpec>(ccdbRequest, sclOpts, enableIDCs, enableMShape)},
    Options{
      {"ion-drift-time", VariantType::Float, -1.f, {"Overwrite ion drift time if a value >0 is provided"}},
      {"max-time-for-weights", VariantType::Float, 500.f, {"Maximum possible integration time in ms when weights are used"}},
      {"m-shape-scaling-factor", VariantType::Float, 1.f, {"Scale M-shape scaler with this value"}},
      {"disableWeights", VariantType::Bool, false, {"Disable weights for TPC scalers"}},
      {"enableStreamer", VariantType::Bool, false, {"Enable streaming of M-shape scalers"}},
      {"n-threads", VariantType::Int, 4, {"Number of threads used for the M-shape correction"}},
      {"n-knots-y", VariantType::Int, 4, {"Number of knots in y-direction used for the M-shape correction"}},
      {"n-knots-z", VariantType::Int, 4, {"Number of knots in z-direction used for the M-shape correction"}}}};
}

} // namespace tpc
} // namespace o2
