#ifndef O2_DATAFORMATS_RICH_CLUSTER_H
#define O2_DATAFORMATS_RICH_CLUSTER_H
#include "DataFormatsRICH/Digit.h"
#include <cstdint>
namespace o2::rich
{
// v1: lossless one-digit cluster. The complete original digit is retained.
class Cluster
{
 public:
  Cluster() = default;
  Cluster(const Digit& digit, uint32_t index) : mDigit(digit), mDigitIndex(index) {}
  const Digit& getDigit() const { return mDigit; }
  uint32_t getDigitIndex() const { return mDigitIndex; }
  unsigned getNDigits() const { return 1; }
  int getModule() const { return mDigit.getModule(); }
  int getRow() const { return mDigit.getRow(); }
  int getColumn() const { return mDigit.getColumn(); }
  uint32_t getCharge() const { return mDigit.getCharge(); }
  double getTime() const { return mDigit.getTime(); }
  float getX() const { return mDigit.getX(); }
  float getY() const { return mDigit.getY(); }
  float getZ() const { return mDigit.getZ(); }

 private:
  Digit mDigit;
  uint32_t mDigitIndex = 0;
  ClassDefNV(Cluster, 1);
};
} // namespace o2::rich
#endif
