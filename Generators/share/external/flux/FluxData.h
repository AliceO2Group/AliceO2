/// \author nicolo.valle@cern.ch

#ifndef ALICE3_INPUT_FLUX_DATA_H
#define ALICE3_INPUT_FLUX_DATA_H
#include <array>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>


namespace alice3flux
{
struct Particle {
  int pdg;
  double px, py, pz, x, y, z;
};
class Input
{
 public:
  explicit Input(const char* filename) : stream(filename)
  {
    std::string version;
    int nIons;
    if (!(stream >> version) || version != "ALICE3_FLUX_V1" ||
        !(stream >> nEvents >> nIons >> bounds[0] >> bounds[1] >> bounds[2])) {
      throw std::runtime_error("Invalid prepared flux file: " + std::string(filename));
    }
    for (int i = 0, pdg; i < nIons; ++i) {
      if (!(stream >> pdg)) {
        throw std::runtime_error("Truncated flux ion header");
      }
      ions.push_back(pdg);
    }
  }
  std::vector<Particle> next(long long& primID)
  {
    size_t n;
    if (!(stream >> primID >> n)) {
      throw std::runtime_error("Flux exhausted before requested event count");
    }
    std::vector<Particle> particles(n);
    for (auto& p : particles) {
      if (!(stream >> p.pdg >> p.px >> p.py >> p.pz >> p.x >> p.y >> p.z)) {
        throw std::runtime_error("Truncated prepared flux event");
      }
    }
    return particles;
  }
  int nEvents = 0;
  std::array<double, 3> bounds;
  std::vector<int> ions;

 private:
  std::ifstream stream;
};
} // namespace alice3flux
#endif
