/// \author nicolo.valle@cern.ch

#include "FluxData.h"
#include "FairIon.h"
#include "FairModule.h"
#include "FairRunSim.h"
#include "Generators/Generator.h"
#include "Generators/PrimaryGenerator.h"
#include "SimulationDataFormat/MCEventHeader.h"
#include "SimulationDataFormat/MCUtils.h"
#include "TDatabasePDG.h"
#include "TGeoBBox.h"
#include "TGeoManager.h"
#include "TParticle.h"
#include "TSystem.h"
#include <algorithm>
#include <cmath>


// Added last, before FairMCApplication closes/imports the TGeo geometry.
// Only the world air box grows; the detector geometry and primary positions stay fixed.
class FluxWorldEnvelope : public FairModule
{
 public:
  explicit FluxWorldEnvelope(std::array<double, 3> bounds)
    : FairModule("FluxWorldEnvelope", "World containing external flux"), mBounds(bounds) {}
  void ConstructGeometry() override
  {
    auto* box = dynamic_cast<TGeoBBox*>(gGeoManager->GetTopVolume()->GetShape());
    if (!box) {
      throw std::runtime_error("Expected O2's box-shaped cave volume");
    }
    box->SetBoxDimensions(std::max(box->GetDX(), mBounds[0]),
                          std::max(box->GetDY(), mBounds[1]),
                          std::max(box->GetDZ(), mBounds[2]));
    LOG(info) << "Flux world half-lengths [cm]: " << box->GetDX() << ", "
              << box->GetDY() << ", " << box->GetDZ();
  }

 private:
  std::array<double, 3> mBounds;
};

class GeneratorFlux final : public o2::eventgen::Generator
{
 public:
  explicit GeneratorFlux(const char* filename) : mInput(filename)
  {
    setPositionUnit(1.); // Input already in cm; Generator defaults to mm.
    setTimeUnit(1.);     // Seconds. No boundary timestamps are supplied.
    auto* run = FairRunSim::Instance();
    if (!run) {
      throw std::runtime_error("GeneratorFlux requires an active FairRunSim");
    }
    for (int pdg : mInput.ions) {
      int z = (pdg / 10000) % 1000, a = (pdg / 10) % 1000;
      std::string name = "flux_ion_" + std::to_string(z) + "_" + std::to_string(a);
      run->AddNewIon(new FairIon(name.c_str(), z, a, z));
    }
    run->AddModule(new FluxWorldEnvelope(mInput.bounds));
  }
  bool Init() override
  {
    // The serial o2sim macro in this checkout does not pass --vertexMode to
    // PrimaryGenerator. Enforce it here, after FairRunSim installs that object.
    auto* primary = dynamic_cast<o2::eventgen::PrimaryGenerator*>(
      FairRunSim::Instance()->GetPrimaryGenerator());
    if (!primary) {
      throw std::runtime_error("Expected O2 PrimaryGenerator");
    }
    primary->setVertexMode(o2::conf::VertexMode::kNoVertex);
    primary->SmearVertexXY(false);
    primary->SmearVertexZ(false);
    primary->SmearGausVertexXY(false);
    primary->SmearGausVertexZ(false);
    return Generator::Init();
  }
  bool generateEvent() override
  {
    if (mEvent++ >= mInput.nEvents) {
      throw std::runtime_error("Requested too many flux events");
    }
    mEventParticles = mInput.next(mPrimID);
    return true;
  }
  bool importParticles() override
  {
    for (const auto& p : mEventParticles) {
      auto* definition = TDatabasePDG::Instance()->GetParticle(p.pdg);
      if (!definition) {
        throw std::runtime_error("PDG not registered: " + std::to_string(p.pdg));
      }
      double mass = definition->Mass();
      double energy = std::sqrt(p.px * p.px + p.py * p.py + p.pz * p.pz + mass * mass);
      mParticles.emplace_back(p.pdg, 1, -1, -1, -1, -1,
                              p.px, p.py, p.pz, energy, p.x, p.y, p.z, 0.);
      o2::mcutils::MCGenHelper::encodeParticleStatusAndTracking(mParticles.back(), true);
    }
    return true;
  }
  void updateHeader(o2::dataformats::MCEventHeader* header) override
  {
    header->putInfo("flux_PrimID", mPrimID);
    header->putInfo("flux_nPrimaries", static_cast<int>(mEventParticles.size()));
  }

 private:
  alice3flux::Input mInput;
  std::vector<alice3flux::Particle> mEventParticles;
  long long mPrimID = -1;
  int mEvent = 0;
};

FairGenerator* GeneratorFromFlux()
{
  const char* input = gSystem->Getenv("ALICE3_FLUX_DATA");
  if (!input) {
    throw std::runtime_error("ALICE3_FLUX_DATA must point to events.dat");
  }
  return new GeneratorFlux(input);
}
