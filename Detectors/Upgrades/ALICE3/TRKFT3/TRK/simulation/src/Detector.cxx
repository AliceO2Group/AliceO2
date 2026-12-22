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

#include "TRKSimulation/Detector.h"

#include "DetectorsBase/Stack.h"

#include "TRKBase/Specs.h"
#include "TRKBase/TRKBaseParam.h"
#include "DataFormatsTRKFT3/Hit.h"
#include "TRKSimulation/TRKMLCADBuilder.h"
#include "TRKSimulation/VDGeometryBuilder.h"
#include "TRKSimulation/VDSensorRegistry.h"
#include <TGeoVolume.h>
#include <TVirtualMC.h>
#include <TVirtualMCStack.h>

#include <FairVolume.h>

#include <string>
#include <type_traits>

using o2::trkft3::Hit;

namespace o2
{
namespace trk
{

float getDetLengthFromEta(const float eta, const float radius)
{
  return 2. * (10. + radius * std::cos(2 * std::atan(std::exp(-eta))));
}

Detector::Detector()
  : o2::base::DetImpl<Detector>("TRK", true),
    mTrackData(),
    mHits(o2::utils::createSimVector<o2::trkft3::Hit>())
{
}

Detector::Detector(bool active)
  : o2::base::DetImpl<Detector>("TRK", true),
    mTrackData(),
    mHits(o2::utils::createSimVector<o2::trkft3::Hit>())
{
  auto& trkPars = TRKBaseParam::Instance();

  if (trkPars.configFile != "") {
    configFromFile(trkPars.configFile);
  } else {
    configMLOT();
    configToFile();
    configServices();
  }

  LOGP(info, "Summary of TRK configuration:");
  for (auto& layer : mLayers) {
    LOGP(info, "Layer: {} name: {} r: {} cm | z: {} cm | thickness: {} cm", layer->getNumber(), layer->getName(), layer->getInnerRadius(), layer->getZ(), layer->getChipThickness());
  }
}

Detector::Detector(const Detector& other)
  : o2::base::DetImpl<Detector>(other),
    mTrackData(),
    mHits(o2::utils::createSimVector<o2::trkft3::Hit>())
{
}

Detector::~Detector()
{
  if (mHits) {
    o2::utils::freeSimVector(mHits);
  }
}

void Detector::ConstructGeometry()
{
  createMaterials();
  createGeometry();
}

void Detector::configMLOT()
{
  auto& trkPars = TRKBaseParam::Instance();

  mLayers.clear();

  const std::vector<float> rInn{7.f, 9.f, 12.f, 20.f, 30.f, 45.f, 60.f, 80.f};
  const float thick = 100.e-3;

  switch (trkPars.layoutMLOT) {
    case kCylindrical: {
      const std::vector<float> length{127.985f, 127.985f, 127.985f, 127.985f, 127.985f, 255.9f, 255.9f, 255.9f};
      LOGP(warning, "Loading cylindrical configuration for ALICE3 TRK");
      for (int i{0}; i < constants::ML::nLayers + constants::OT::nLayers; ++i) {
        std::string name = GeometryTGeo::getTRKLayerPattern() + std::to_string(i);
        mLayers.push_back(std::make_unique<TRKCylindricalLayer>(i, name, rInn[i], length[i], thick, MatBudgetParamMode::Thickness));
      }
      break;
    }
    case kSegmented: {
      const std::vector<float> tiltAngles{11.2f, 11.9f, 11.4f, 0.f, 0.f, 0.f, 0.f, 0.f};
      // const std::vector<float> tiltAngles{10.f, 16.1f, 19.2f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const std::vector<int> nStaves{10, 14, 18, 26, 38, 32, 42, 56};
      // const std::vector<int> nStaves{10, 16, 22, 26, 38, 32, 42, 56};
      const std::vector<int> nMods{11, 11, 11, 11, 11, 22, 22, 22};

      const std::vector<float> stagOffsets{0.f, 0.f, 0.f, 1.17f, 0.89f};

      LOGP(warning, "Loading segmented configuration for ALICE3 TRK");
      for (int i{0}; i < constants::ML::nLayers + constants::OT::nLayers; ++i) {
        std::string name = GeometryTGeo::getTRKLayerPattern() + std::to_string(i);
        if (i < constants::ML::nLayers) {
          mLayers.push_back(std::make_unique<TRKMLLayer>(i, name, rInn[i], stagOffsets[i], tiltAngles[i], nStaves[i], nMods[i], thick, MatBudgetParamMode::Thickness));
        } else {
          mLayers.push_back(std::make_unique<TRKOTLayer>(i, name, rInn[i], tiltAngles[i], nStaves[i], nMods[i], thick, MatBudgetParamMode::Thickness));
        }
      }
      break;
    }
    case kSimplifiedRealistic: {
      // Same ML as segmented; OT uses the detailed (realistic) barrel.
      const std::vector<float> tiltAngles{11.2f, 11.9f, 11.4f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const std::vector<int> nMods{11, 11, 11, 11, 11, 22, 22, 22};
      const std::vector<float> stagOffsets{0.f, 0.f, 0.f, 1.17f, 0.89f};

      // OT: L9/L10 radii from the mechanical CAD, L8 at 442 mm; staves per ring (15/21/28 per quarter barrel)
      std::vector<float> rInnReal = rInn;
      rInnReal[constants::ML::nLayers + 0] = 44.2f;
      rInnReal[constants::ML::nLayers + 1] = 62.0f;
      rInnReal[constants::ML::nLayers + 2] = 82.0f;
      const std::vector<int> nStaves{10, 14, 18, 26, 38, 30, 42, 56};

      LOGP(warning, "Loading simplified-realistic configuration for ALICE3 TRK");
      for (int i{0}; i < constants::ML::nLayers + constants::OT::nLayers; ++i) {
        std::string name = GeometryTGeo::getTRKLayerPattern() + std::to_string(i);
        if (i < constants::ML::nLayers) {
          mLayers.push_back(std::make_unique<TRKMLLayer>(i, name, rInnReal[i], stagOffsets[i], tiltAngles[i], nStaves[i], nMods[i], thick, MatBudgetParamMode::Thickness));
        } else {
          mLayers.push_back(std::make_unique<TRKOTLayerRealistic>(i, name, rInnReal[i], tiltAngles[i], nStaves[i], nMods[i], thick, MatBudgetParamMode::Thickness));
        }
      }
      break;
    }
    default:
      LOGP(fatal, "Unknown option {} for configMLOT", static_cast<int>(trkPars.layoutMLOT));
      break;
  }
}

void Detector::configFromFile(std::string fileName)
{
  // Override the default geometry if config file provided
  std::ifstream confFile(fileName);
  if (!confFile.good()) {
    LOGP(fatal, "File {} not found, aborting.", fileName);
  }

  auto& trkPars = TRKBaseParam::Instance();

  mLayers.clear();

  LOGP(info, "Overriding geometry of ALICE3 TRK using {} file.", fileName);

  std::string line;
  std::vector<float> tmpBuff;
  int layerCount{0};
  while (std::getline(confFile, line)) {
    if (line[0] == '/') {
      continue;
    }
    tmpBuff.clear();
    std::stringstream ss(line);
    float val;
    std::string substr;
    while (getline(ss, substr, '\t')) {
      tmpBuff.push_back(std::stof(substr));
    }

    std::string name = GeometryTGeo::getTRKLayerPattern() + std::to_string(layerCount);

    switch (trkPars.layoutMLOT) {
      case kCylindrical: {
        // Expected column mapping in the text file (separated by \t):
        // tmpBuff[0] = rInn
        // tmpBuff[1] = length
        // tmpBuff[2] = thick
        // tmpBuff[3] = matBudgetMode (optional, default = Thickness)

        // Cylindrical requires at least 3 parameters
        if (tmpBuff.size() < 3) {
          LOGP(fatal, "Invalid configuration for cylindrical layer {}: insufficient parameters.", layerCount);
        }

        float rInn = tmpBuff[0];
        float length = tmpBuff[1];
        float thick = tmpBuff[2];

        // Default mode is Thickness
        MatBudgetParamMode matBudgetMode = MatBudgetParamMode::Thickness;
        if (tmpBuff.size() >= 4) {
          matBudgetMode = static_cast<MatBudgetParamMode>(static_cast<int>(tmpBuff[3]));
        }

        mLayers.push_back(std::make_unique<TRKCylindricalLayer>(layerCount, name, rInn, length, thick, matBudgetMode));
        break;
      }
      case kSegmented:
      case kSimplifiedRealistic: {
        // Expected column mapping in the text file (separated by \t):
        // tmpBuff[0] = rInn
        // tmpBuff[1] = thick
        // tmpBuff[2] = tiltAngle
        // tmpBuff[3] = nStaves
        // tmpBuff[4] = nMods
        // tmpBuff[5] = stagOffset (required ONLY for ML)
        // tmpBuff[6] = matBudgetMode (optional, default = Thickness)
        // tmpBuff[7] = rInnRow (optional, ML only, default = 0): which staves of a staggered layer sit at
        //              rInn, 0 = even, 1 = odd (needs tmpBuff[6]); in the flipped layer the rInn row is the outer one
        // tmpBuff[8] = phiOffset (optional, ML only, default = 0): rotation of all the staves of the layer about
        //              the beam axis, in degrees, counterclockwise as phi (needs tmpBuff[6] and tmpBuff[7])

        // Base parameters for all segmented layers (at least 5 needed)
        if (tmpBuff.size() < 5) {
          LOGP(fatal, "Invalid configuration for segmented layer {}: missing base parameters.", layerCount);
        }

        float rInn = tmpBuff[0];
        float thick = tmpBuff[1];
        float tiltAngle = tmpBuff[2];
        int nStaves = static_cast<int>(tmpBuff[3]);
        int nMods = static_cast<int>(tmpBuff[4]);

        // Default mode is Thickness
        MatBudgetParamMode matBudgetMode = MatBudgetParamMode::Thickness;

        if (layerCount < constants::ML::nLayers) {
          // ML layers require stagOffset (index 5)
          if (tmpBuff.size() < 6) {
            LOGP(fatal, "Invalid configuration for ML layer {}: stagOffset is missing.", layerCount);
          }
          float stagOffset = tmpBuff[5];

          if (tmpBuff.size() >= 7) {
            matBudgetMode = static_cast<MatBudgetParamMode>(static_cast<int>(tmpBuff[6]));
          }
          const int rInnRow = (tmpBuff.size() >= 8) ? static_cast<int>(tmpBuff[7]) : 0;
          const float phiOffset = (tmpBuff.size() >= 9) ? tmpBuff[8] : 0.f;

          mLayers.push_back(std::make_unique<TRKMLLayer>(layerCount, name, rInn, stagOffset, tiltAngle, nStaves, nMods, thick, matBudgetMode, rInnRow, phiOffset));
        } else {
          // OT layers do NOT have stagOffset. The optional mode is at index 5.
          if (tmpBuff.size() >= 6) {
            matBudgetMode = static_cast<MatBudgetParamMode>(static_cast<int>(tmpBuff[5]));
          }

          if (trkPars.layoutMLOT == kSimplifiedRealistic) {
            mLayers.push_back(std::make_unique<TRKOTLayerRealistic>(layerCount, name, rInn, tiltAngle, nStaves, nMods, thick, matBudgetMode));
          } else {
            mLayers.push_back(std::make_unique<TRKOTLayer>(layerCount, name, rInn, tiltAngle, nStaves, nMods, thick, matBudgetMode));
          }
        }
        break;
      }
      default:
        LOGP(fatal, "Unknown option {} for configMLOT", static_cast<int>(trkPars.layoutMLOT));
        break;
    }

    ++layerCount;
  }
}

void Detector::configToFile(std::string fileName)
{
  LOGP(info, "Exporting TRK Detector layout to {}", fileName);
  std::ofstream conFile(fileName.c_str(), std::ios::out);
  conFile << "/// TRK configuration file: inn_radius  z_length  lay_thickness" << std::endl;
  for (const auto& layer : mLayers) {
    conFile << layer->getInnerRadius() << "\t" << layer->getZ() << "\t" << layer->getChipThickness() << std::endl;
  }
}

void Detector::configServices()
{
  mServices = TRKServices();
}

void Detector::createMaterials()
{
  int ifield = 2;      // ?
  float fieldm = 10.0; // ?
  o2::base::Detector::initFieldTrackingParams(ifield, fieldm);

  float tmaxfdSi = 0.1;    // .10000E+01; // Degree
  float stemaxSi = 0.0075; //  .10000E+01; // cm
  float deemaxSi = 0.1;    // 0.30000E-02; // Fraction of particle's energy 0<deemax<=1
  float epsilSi = 1.0E-4;  // .10000E+01;
  float stminSi = 0.0;     // cm "Default value used"

  float tmaxfdAir = 0.1;        // .10000E+01; // Degree
  float stemaxAir = .10000E+01; // cm
  float deemaxAir = 0.1;        // 0.30000E-02; // Fraction of particle's energy 0<deemax<=1
  float epsilAir = 1.0E-4;      // .10000E+01;
  float stminAir = 0.0;         // cm "Default value used"

  float tmaxfdCer = 0.1;        // .10000E+01; // Degree
  float stemaxCer = .10000E+01; // cm
  float deemaxCer = 0.1;        // 0.30000E-02; // Fraction of particle's energy 0<deemax<=1
  float epsilCer = 1.0E-4;      // .10000E+01;
  float stminCer = 0.0;         // cm "Default value used"

  // Tracking parameters shared by the passive materials below
  float tmaxfdPas = 0.1;
  float stemaxPas = 1.0;
  float deemaxPas = 0.1;
  float epsilPas = 1.0E-4;
  float stminPas = 0.0;

  // AIR
  float aAir[4] = {12.0107, 14.0067, 15.9994, 39.948};
  float zAir[4] = {6., 7., 8., 18.};
  float wAir[4] = {0.000124, 0.755267, 0.231781, 0.012827};
  float dAir = 1.20479E-3;

  // Carbon fiber
  float aCf[2] = {12.0107, 1.00794};
  float zCf[2] = {6., 1.};

  // FPC: constants::OT::fpc::nCopperLayers fully filled copper layers, the rest of the thickness polyimide
  // (Kapton, C22H10N2O5, 1.42 g/cm3). Two 18 um layers in 0.2 mm: 58 % Cu by weight, 2.78 g/cm3, X0 = 6.5 cm
  const double fpcCu = constants::OT::fpc::nCopperLayers * constants::OT::fpc::copperThickness;
  const double fpcCuMass = fpcCu * 8.96, fpcPiMass = (constants::OT::fpc::thickness - fpcCu) * 1.42;
  const float fpcPi = fpcPiMass / (fpcCuMass + fpcPiMass);
  float aFpc[5] = {63.546f, 12.0107f, 1.00794f, 14.0067f, 15.9994f}; // Cu, C, H, N, O
  float zFpc[5] = {29.f, 6.f, 1.f, 7.f, 8.f};
  float wFpc[5] = {1.f - fpcPi, 0.6911f * fpcPi, 0.0264f * fpcPi, 0.0733f * fpcPi, 0.2092f * fpcPi};
  float dFpc = (fpcCuMass + fpcPiMass) / constants::OT::fpc::thickness;

  // OT module connector (Hirose FH29DJ-120S-0.2SHW), smeared over its envelope (25.82 x 4.55 x 1.2 mm):
  // 0.23 g, of which ~60% is the PPS insulator (with 40% glass fibre) and ~40% the phosphor bronze
  // (Cu94 Sn6) contacts and metal fittings. X0 = 11.8 cm. The envelope is made twice as thick (see connector::thickness).
  float aConn[7] = {12.0107f, 1.00794f, 32.065f, 28.0855f, 15.9994f, 63.546f, 118.71f}; // C, H, S, Si, O, Cu, Sn
  float zConn[7] = {6.f, 1.f, 16.f, 14.f, 8.f, 29.f, 50.f};
  float wConn[7] = {0.2398f, 0.0133f, 0.1066f, 0.1121f, 0.1282f, 0.3760f, 0.0240f};
  float dConn = 1.63f;

  // SMD capacitors: BaTiO3 ceramic, X0 = 1.86 cm
  float aBaTiO3[3] = {137.327f, 47.867f, 15.9994f};
  float zBaTiO3[3] = {56.f, 22.f, 8.f};
  float wBaTiO3[3] = {0.5879f, 0.2054f, 0.2067f};
  float dBaTiO3 = 6.0f;

  // FR4 (PCB laminate) for the end-of-stave cards: 60% glass (SiO2) + 40% epoxy by weight
  float aFr4[4] = {28.0855f, 15.9994f, 12.0107f, 1.00794f}; // Si, O, C, H
  float zFr4[4] = {14.f, 8.f, 6.f, 1.f};
  float wFr4[4] = {0.2804f, 0.3836f, 0.3040f, 0.0320f};
  float dFr4 = 1.85f;

  // Lead-free SAC305 solder (Sn96.5 Ag3.0 Cu0.5 by weight) of the SMD joints on the OT FPC, X0 ~ 1.2 cm
  float aSolder[3] = {118.71f, 107.868f, 63.546f};
  float zSolder[3] = {50.f, 47.f, 29.f};
  float wSolder[3] = {0.965f, 0.030f, 0.005f};
  float dSolder = 7.38f;

  // Packaged ICs and optical modules of the OT end-of-stave card (lpGBT, bPOL12V, VTRx+): silica-filled
  // mould and substrate, silicon, solder balls and copper. Density and X0 (6.5 cm) are set so that a
  // 1 mm lpGBT is 0.25 g and 1.5 % x/X0, as in the EoS card design study.
  float aPackage[6] = {28.0855f, 15.9994f, 12.0107f, 1.00794f, 63.546f, 118.71f}; // Si, O, C, H, Cu, Sn
  float zPackage[6] = {14.f, 8.f, 6.f, 1.f, 29.f, 50.f};
  float wPackage[6] = {0.3337f, 0.2978f, 0.1080f, 0.0105f, 0.1500f, 0.1000f};
  float dPackage = 3.09f;

  o2::base::Detector::Mixture(1, "AIR$", aAir, zAir, dAir, 4, wAir);
  o2::base::Detector::Medium(1, "AIR$", 1, 0, ifield, fieldm, tmaxfdAir, stemaxAir, deemaxAir, epsilAir, stminAir);

  o2::base::Detector::Material(3, "SILICON$", 0.28086E+02, 0.14000E+02, 0.23300E+01, 0.93600E+01, 0.99900E+03);
  o2::base::Detector::Medium(3, "SILICON$", 3, 0, ifield, fieldm, tmaxfdSi, stemaxSi, deemaxSi, epsilSi, stminSi);

  // Carbon fibre: carbon at 1.45 g/cm3, X0 = 29.3 cm (the radiation length argument is not used)
  o2::base::Detector::Material(4, "CARBONFIBER$", 12.0107f, 6.f, 1.45f, 27.0f, 999.f);
  o2::base::Detector::Medium(4, "CARBONFIBER$", 4, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  o2::base::Detector::Mixture(5, "FPC$", aFpc, zFpc, dFpc, 5, wFpc);
  o2::base::Detector::Medium(5, "FPC$", 5, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  o2::base::Detector::Mixture(6, "CONNECTOR$", aConn, zConn, dConn, 7, wConn);
  o2::base::Detector::Medium(6, "CONNECTOR$", 6, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  o2::base::Detector::Mixture(7, "BATIO3$", aBaTiO3, zBaTiO3, dBaTiO3, 3, wBaTiO3);
  o2::base::Detector::Medium(7, "BATIO3$", 7, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  // PEEK polymer for the module lugs, the stave holders and the end pieces. The radiation length
  // argument is not used: X0 = 32.2 cm follows from A, Z and density (real PEEK, C19H12O3: 31.5 cm)
  o2::base::Detector::Material(8, "PEEK$", 12.0107f, 6.f, 1.32f, 20.0f, 999.f);
  o2::base::Detector::Medium(8, "PEEK$", 8, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  o2::base::Detector::Mixture(9, "FR4$", aFr4, zFr4, dFr4, 4, wFr4);
  o2::base::Detector::Medium(9, "FR4$", 9, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  // Copper planes of the end-of-stave cards: X0 = 1.436 cm
  o2::base::Detector::Material(10, "COPPER$", 63.546f, 29.f, 8.96f, 1.436f, 999.f);
  o2::base::Detector::Medium(10, "COPPER$", 10, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  o2::base::Detector::Mixture(11, "SOLDER$", aSolder, zSolder, dSolder, 3, wSolder);
  o2::base::Detector::Medium(11, "SOLDER$", 11, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);

  o2::base::Detector::Mixture(12, "PACKAGE$", aPackage, zPackage, dPackage, 6, wPackage);
  o2::base::Detector::Medium(12, "PACKAGE$", 12, 0, ifield, fieldm, tmaxfdPas, stemaxPas, deemaxPas, epsilPas, stminPas);
}

void Detector::createGeometry()
{
  TGeoManager* geoManager = gGeoManager;
  TGeoVolume* vALIC = geoManager->GetVolume("barrel");
  if (!vALIC) {
    LOGP(fatal, "Could not find barrel volume while constructing TRK geometry");
  }
  new TGeoVolumeAssembly(GeometryTGeo::getTRKVolPattern());
  TGeoVolume* vTRK = geoManager->GetVolume(GeometryTGeo::getTRKVolPattern());
  vALIC->AddNode(vTRK, 2, new TGeoTranslation(0, 30., 0));

  char vstrng[100] = "TRKVol";
  vTRK->SetTitle(vstrng);

  auto& trkPars = TRKBaseParam::Instance();

  // ML layers from a CAD package instead of TRKMLLayer (TRKBase.layoutML=kCAD); the OT stays native
  const bool cadML = trkPars.getLayoutML() == kCAD;
  if (cadML && trkPars.getLayoutMLOT() == kCylindrical) {
    LOGP(fatal, "TRKBase.layoutML=kCAD needs a segmented MLOT layout (kSegmented or kSimplifiedRealistic), not kCylindrical");
  }
  for (auto& layer : mLayers) {
    if (cadML && layer->getNumber() < constants::ML::nLayers) {
      continue;
    }
    layer->createLayer(vTRK);
  }
  if (cadML) {
    createMLFromCAD(vTRK);
  }

  // Add service for inner tracker
  mServices.createServices(vTRK);

  // Build the VD using the petal builder
  // Choose the VD design based on TRKBaseParam.layoutVD
  o2::trk::clearVDSensorRegistry();

  if (trkPars.irisOpenFraction > 0.f && (trkPars.layoutVD == kIRISFullCyl || trkPars.layoutVD == kIRISFullCyl3InclinedWalls)) {
    LOG(fatal) << "TRKBase.irisOpenFraction > 0 (open IRIS) is only available for the petal layouts (kIRIS4, kIRIS5, kIRIS4a), not for layout " << static_cast<int>(trkPars.layoutVD);
  }

  switch (trkPars.layoutVD) {
    case kIRIS4:
      LOG(info) << "Building VD with IRIS4 layout";
      o2::trk::createIRIS4Geometry(vTRK);
      break;
    case kIRISFullCyl:
      LOG(info) << "Building VD with IRIS fully cylindrical layout";
      o2::trk::createIRISGeometryFullCyl(vTRK);
      break;
    case kIRISFullCyl3InclinedWalls:
      LOG(info) << "Building VD with IRIS fully cylindrical layout with 3 inclined walls";
      o2::trk::createIRISGeometry3InclinedWalls(vTRK);
      break;
    case kIRIS5:
      LOG(info) << "Building VD with IRIS5 layout";
      o2::trk::createIRIS5Geometry(vTRK);
      break;
    case kIRIS4a:
      LOG(info) << "Building VD with IRIS4a layout";
      o2::trk::createIRIS4aGeometry(vTRK);
      break;
    default:
      LOG(fatal) << "Unknown VD layout option: " << static_cast<int>(trkPars.layoutVD);
      break;
  }

  // Fill sensor names from registry right after geometry creation
  const auto& regs = o2::trk::vdSensorRegistry();
  mNumberOfVolumesVD = static_cast<int>(regs.size());
  mNumberOfVolumes = mNumberOfVolumesVD + mLayers.size();
  mSensorName.resize(mNumberOfVolumes);

  // Fill VD sensor names from registry
  int VDvolume = 0;
  for (const auto& sensor : regs) {
    mSensorName[VDvolume] = sensor.name;
    VDvolume++;
  }

  // Add MLOT sensor names
  for (int i = 0; i < mLayers.size(); i++) {
    mSensorName[VDvolume++].Form("%s%d", GeometryTGeo::getTRKSensorPattern(), i);
  }

  for (auto vd : mSensorName) {
    std::cout << "Volume name: " << vd << std::endl;
  }

  mServices.excavateFromVacuum("IRIS_CUTOUTsh");
  mServices.registerVacuum(vTRK);
}

void Detector::InitializeO2Detector()
{
  LOG(info) << "Initialize TRK O2Detector";
  mGeometryTGeo = GeometryTGeo::Instance();
  defineSensitiveVolumes();

  mSensorID.resize(mNumberOfVolumes); // hardcoded. TODO: change size when a different namingh scheme for VD is in place. Ideally could be 4 petals + 8 layers = 12
  for (int i = 0; i < mNumberOfVolumes; i++) {
    mSensorID[i] = gMC ? TVirtualMC::GetMC()->VolId(mSensorName[i]) : 0; // Volume ID from the Geant geometry
    LOGP(info, "{}: mSensorID={}, mSensorName={}", i, mSensorID[i], mSensorName[i].Data());
  }
}

void Detector::defineSensitiveVolumes()
{
  TGeoManager* geoManager = gGeoManager;
  TGeoVolume* v;

  TString volumeName;
  LOGP(info, "Adding TRK Sensitive Volumes");

  // Register VD sensors created by VDGeometryBuilder
  for (const auto& s : o2::trk::vdSensorRegistry()) {
    TGeoVolume* v = gGeoManager->GetVolume(s.name.c_str());
    if (!v) {
      LOGP(warning, "VD sensor volume '{}' not found", s.name);
      continue;
    }
    LOGP(info, "Adding VD Sensitive Volume {}", v->GetName());
    AddSensitiveVolume(v);
    // Optionally track first/last layers for TR references:
    if (s.region == o2::trk::VDSensorDesc::Region::Barrel && (s.idx == 0 /*innermost*/)) {
      mFirstOrLastLayers.push_back(s.name);
    }
  }

  // The names of the TRK sensitive volumes have the format: TRKLayer(0...mLayers.size()-1)
  for (int j{0}; j < mLayers.size(); j++) {
    volumeName = GeometryTGeo::getTRKSensorPattern() + TString::Itoa(j, 10);
    if (j == mLayers.size() - 1) {
      mFirstOrLastLayers.push_back(volumeName.Data());
    }
    LOGP(info, "Trying {}", volumeName.Data());
    v = geoManager->GetVolume(volumeName.Data());
    LOGP(info, "Adding TRK Sensitive Volume {}", v->GetName());
    AddSensitiveVolume(v);
  }
}

void Detector::EndOfEvent() { Reset(); }

void Detector::Register()
{
  // This will create a branch in the output tree called Hit, setting the last
  // parameter to kFALSE means that this collection will not be written to the file,
  // it will exist only during the simulation

  if (FairRootManager::Instance()) {
    FairRootManager::Instance()->RegisterAny(addNameTo("Hit").data(), mHits, true);
  }
}

void Detector::Reset()
{
  if (!o2::utils::ShmManager::Instance().isOperational()) {
    mHits->clear();
  }
}

bool Detector::InsideFirstOrLastLayer(std::string layerName)
{
  bool inside = false;
  for (auto& firstOrLastLayer : mFirstOrLastLayers) {
    if (firstOrLastLayer == layerName) {
      inside = true;
      break;
    }
  }
  return inside;
}

bool Detector::ProcessHits(FairVolume* vol)
{
  // This method is called from the MC stepping
  if (!(fMC->TrackCharge())) {
    return false;
  }

  int subDetID = -1;
  int layer = -1;
  int volume = 0;
  int volID = vol->getMCid();

  bool notSens = false;
  while ((volume < mNumberOfVolumes) && (notSens = (volID != mSensorID[volume]))) {
    ++volume; /// there are 44 volumes, 36 for the VD (1 for each sensing element) and 8 for the MLOT (1 for each layer)
  }

  if (notSens) {
    return kFALSE; // RS: can this happen? This method must be called for sensors only?
  }

  if (volume < mNumberOfVolumesVD) {
    subDetID = 0; // VD. For the moment each "chip" is a volume./// TODO: change this logic once the naming scheme is changed
  } else {
    subDetID = 1; // MLOT
    layer = volume - mNumberOfVolumesVD;
  }

  // Is it needed to keep a track reference when the outer ITS volume is encountered?
  auto stack = (o2::data::Stack*)fMC->GetStack();
  // if (fMC->IsTrackExiting() && (lay == 0 || lay == mLayers.size() - 1)) {
  if (fMC->IsTrackExiting() && InsideFirstOrLastLayer(vol->GetName())) {
    // Keep the track refs for the innermost and outermost layers only
    o2::TrackReference tr(*fMC, GetDetId());
    tr.setTrackID(stack->GetCurrentTrackNumber());
    tr.setUserId(volume);
    stack->addTrackReference(tr);
  }
  bool startHit = false, stopHit = false;
  unsigned char status = 0;
  if (fMC->IsTrackEntering()) {
    status |= Hit::kTrackEntering;
  }
  if (fMC->IsTrackInside()) {
    status |= Hit::kTrackInside;
  }
  if (fMC->IsTrackExiting()) {
    status |= Hit::kTrackExiting;
  }
  if (fMC->IsTrackOut()) {
    status |= Hit::kTrackOut;
  }
  if (fMC->IsTrackStop()) {
    status |= Hit::kTrackStopped;
  }
  if (fMC->IsTrackAlive()) {
    status |= Hit::kTrackAlive;
  }

  // track is entering or created in the volume
  if ((status & Hit::kTrackEntering) || (status & Hit::kTrackInside && !mTrackData.mHitStarted)) {
    startHit = true;
  } else if ((status & (Hit::kTrackExiting | Hit::kTrackOut | Hit::kTrackStopped))) {
    stopHit = true;
  }

  // increment energy loss at all steps except entrance
  if (!startHit) {
    mTrackData.mEnergyLoss += fMC->Edep();
  }
  if (!(startHit | stopHit)) {
    return false; // do noting
  }

  if (startHit) {
    mTrackData.mEnergyLoss = 0.;
    fMC->TrackMomentum(mTrackData.mMomentumStart);
    fMC->TrackPosition(mTrackData.mPositionStart);
    mTrackData.mTrkStatusStart = status;
    mTrackData.mHitStarted = true;
  }
  if (stopHit) {
    TLorentzVector positionStop;
    fMC->TrackPosition(positionStop);

    // Retrieve the indices with the volume path
    int stave(0), halfstave(0), mod(0), chip(0);

    auto& trkPars = TRKBaseParam::Instance();

    if (subDetID == 1) {
      if (trkPars.layoutMLOT == o2::trk::eMLOTLayout::kSegmented) {
        fMC->CurrentVolOffID(1, chip);
        fMC->CurrentVolOffID(2, mod);
        if (mGeometryTGeo->getNumberOfHalfStaves(layer) == 2) {
          fMC->CurrentVolOffID(3, halfstave);
          fMC->CurrentVolOffID(4, stave);
        } else if (mGeometryTGeo->getNumberOfHalfStaves(layer) == 1) {
          fMC->CurrentVolOffID(3, stave);
        } else {
          LOGP(fatal, "Wrong number of halfstaves for layer {}", layer);
        }
      } else if (trkPars.layoutMLOT == o2::trk::eMLOTLayout::kSimplifiedRealistic) {
        // Stave/half-stave/module are assembly volumes here, for which CurrentVolOffID copy
        // numbers all read 0; resolve the indices from the TGeo path at the hit mid-point.
        const TVector3 mid = (mTrackData.mPositionStart.Vect() + positionStop.Vect()) * 0.5;
        gGeoManager->PushPath();
        if (gGeoManager->FindNode(mid.X(), mid.Y(), mid.Z())) {
          auto copyUp = [](int up) { TGeoNode* n = gGeoManager->GetMother(up); return n ? n->GetNumber() : 0; };
          chip = copyUp(1);
          mod = copyUp(2);
          if (mGeometryTGeo->getNumberOfHalfStaves(layer) == 2) {
            halfstave = copyUp(3);
            stave = copyUp(4);
          } else if (mGeometryTGeo->getNumberOfHalfStaves(layer) == 1) {
            stave = copyUp(3);
          } else {
            LOGP(fatal, "Wrong number of halfstaves for layer {}", layer);
          }
        }
        gGeoManager->PopPath();
      }
    } /// if VD, for the moment the volume is the "chipID" so no need to retrieve other elments

    unsigned short chipID = mGeometryTGeo->getChipIndex(subDetID, volume, layer, stave, halfstave, mod, chip);

    // Print(vol, volume, subDetID, layer, stave, halfstave, mod, chip, chipID);

    // mGeometryTGeo->Print();

    Hit* p = addHit(stack->GetCurrentTrackNumber(), chipID, mTrackData.mPositionStart.Vect(), positionStop.Vect(),
                    mTrackData.mMomentumStart.Vect(), mTrackData.mMomentumStart.E(), positionStop.T(),
                    mTrackData.mEnergyLoss, mTrackData.mTrkStatusStart, status);
    // p->SetTotalEnergy(vmc->Etot());

    // RS: not sure this is needed
    // Increment number of Detector det points in TParticle
    stack->addHit(GetDetId());
  }

  return true;
}

o2::trkft3::Hit* Detector::addHit(int trackID, unsigned short detID, const TVector3& startPos, const TVector3& endPos,
                                  const TVector3& startMom, double startE, double endTime, double eLoss, unsigned char startStatus,
                                  unsigned char endStatus)
{
  mHits->emplace_back(trackID, detID, startPos, endPos, startMom, startE, endTime, eLoss, startStatus, endStatus);
  return &(mHits->back());
}

void Detector::Print(FairVolume* vol, int volume, int subDetID, int layer, int stave, int halfstave, int mod, int chip, int chipID) const
{
  int currentVol(0);
  LOG(info) << "Current volume name: " << fMC->CurrentVolName() << " and ID " << fMC->CurrentVolID(currentVol);
  LOG(info) << "volume: " << volume << "/" << mNumberOfVolumes - 1;

  auto& trkPars = TRKBaseParam::Instance();

  if (subDetID == 1) { // MLOT
    if (trkPars.layoutMLOT == o2::trk::eMLOTLayout::kCylindrical) {
      LOG(info) << "off volume name 1 " << fMC->CurrentVolOffName(1) << "  chip: " << chip;
      LOG(info) << "SubDetector ID: " << subDetID << "  Layer: " << layer << "  Chip ID: " << chipID;
    } else {
      LOG(info) << "off volume name 1 " << fMC->CurrentVolOffName(1) << "  chip: " << chip;
      LOG(info) << "off volume name 2  " << fMC->CurrentVolOffName(2) << "  module: " << mod;
      if (mGeometryTGeo->getNumberOfHalfStaves(layer) == 2) { // staggered geometry
        LOG(info) << "off volume name 3  " << fMC->CurrentVolOffName(3) << "  halfstave: " << halfstave;
        LOG(info) << "off volume name 4  " << fMC->CurrentVolOffName(4) << "  stave: " << stave;
        LOG(info) << "SubDetector ID: " << subDetID << "  Layer: " << layer << "  staveinLayer: " << stave << "  Chip ID: " << chipID;
      } else if (mGeometryTGeo->getNumberOfHalfStaves(layer) == 1) { // turbo geometry
        LOG(info) << "off volume name 3  " << fMC->CurrentVolOffName(3) << "  stave: " << stave;
        LOG(info) << "SubDetector ID: " << subDetID << "  Layer: " << layer << "  staveinLayer: " << stave << "  Chip ID: " << chipID;
      }
    }
  } else {
    // VD
    LOG(info) << "SubDetector ID: " << subDetID << "  Chip ID: " << chipID;
  }

  LOG(info);
}

} // namespace trk
} // namespace o2

ClassImp(o2::trk::Detector);

// Define Factory method for calling from the outside
extern "C" {
o2::base::Detector* create_detector_trk(bool active)
{
  return o2::trk::Detector::create(active);
}
}
