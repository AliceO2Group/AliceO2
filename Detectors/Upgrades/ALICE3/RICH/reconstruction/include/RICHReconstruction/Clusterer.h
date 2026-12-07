#ifndef O2_RICH_CLUSTERER_H
#define O2_RICH_CLUSTERER_H
#include "DataFormatsRICH/Cluster.h"
#include <limits>
#include <stdexcept>
#include <vector>
namespace o2::rich
{
// Identity clustering for the first reconstruction version. No new response
// effects; the digit index remains the original per-event index.
inline std::vector<Cluster> clusterize(const std::vector<Digit>& digits)
{
  if (digits.size() > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("Too many digits in one event");
  }
  std::vector<Cluster> clusters;
  clusters.reserve(digits.size());
  for (uint32_t i = 0; i < digits.size(); ++i) {
    clusters.emplace_back(digits[i], i);
  }
  return clusters;
}
} // namespace o2::rich
#endif
