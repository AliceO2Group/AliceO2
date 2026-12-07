#ifndef O2_RICH_CANDIDATE_SELECTION_H
#define O2_RICH_CANDIDATE_SELECTION_H
#include "RICHReconstruction/CherenkovReconstruction.h"
#include <cmath>
#include <algorithm>
namespace o2::rich::reco
{
// Zero disables an individual coarse cut. Longitudinal cut is directional,
// as in the legacy macros, not an absolute cut on delta z.
struct CoarseCuts {
  double xy = 100., z = 50., time = 3.; // cm, cm, ns
  bool accepts(const Vec& hit, double hitTime, const Vec& track, double trackTime) const
  {
    const auto d = sub(hit, track);
    return (xy == 0 || (std::abs(d[0]) <= xy && std::abs(d[1]) <= xy)) &&
           (z == 0 || !((track[2] > 0 && d[2] < -z) || (track[2] < 0 && d[2] > z))) &&
           (time == 0 || std::abs(hitTime - trackTime) <= time);
  }
};
// A rectangular envelope containing both the HTM and ML coarse selections.
inline CoarseCuts enclosingCuts(const CoarseCuts& a, const CoarseCuts& b)
{
  auto wider = [](double x, double y) {
    return x == 0 || y == 0 ? 0. : std::max(x, y);
  };
  return {wider(a.xy, b.xy), wider(a.z, b.z), wider(a.time, b.time)};
}
inline double deltaTimeSigma(double photonSigma, double trackSigma) { return std::hypot(photonSigma, trackSigma); }
inline bool timingCompatible(double residual, double sigma, double nSigma)
{
  return nSigma == 0 || (std::isfinite(residual) && std::abs(residual) <= (sigma == 0 ? 1e-12 : nSigma * sigma));
}
} // namespace o2::rich::reco
#endif
