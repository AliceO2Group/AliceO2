#ifndef O2_RICH_RECO_ROOT_IO_H
#define O2_RICH_RECO_ROOT_IO_H
#include <TFile.h>
#include <TTree.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
namespace o2::rich::reco
{
namespace fs = std::filesystem;
inline void require(bool b, const std::string& s)
{
  if (!b)
    throw std::runtime_error(s);
}
inline std::unique_ptr<TFile> open(const fs::path& p)
{
  std::unique_ptr<TFile> f(TFile::Open(p.c_str(), "READ"));
  require(f && !f->IsZombie(), "Cannot read " + p.string());
  return f;
}
template <class T>
T* object(TFile& f, const char* n)
{
  auto* v = f.Get<T>(n);
  require(v, std::string("Missing ") + n + " in " + f.GetName());
  return v;
}
template <class T>
void bind(TTree* t, const char* n, T* p)
{
  require(t->SetBranchAddress(n, p) >= 0, std::string("Cannot bind ") + n);
}
// Write to a private partial file, never overwrite existing outputs or inputs.
class Output
{
 public:
  explicit Output(fs::path p) : mPath(fs::absolute(p)), mTemp(mPath.string() + ".partial")
  {
    require(!fs::exists(mPath) && !fs::is_symlink(mPath) && !fs::exists(mTemp) && !fs::is_symlink(mTemp), "Output or partial file already exists: " + mPath.string());
    mFile.reset(TFile::Open(mTemp.c_str(), "CREATE"));
    if (!mFile || mFile->IsZombie() || !mFile->IsWritable()) {
      mFile.reset();
      throw std::runtime_error("Cannot create " + mTemp.string());
    }
  }
  ~Output()
  {
    if (mFile)
      mFile->Close();
    if (!mDone) {
      std::error_code ec;
      fs::remove(mTemp, ec);
    }
  }
  TFile& file() { return *mFile; }
  const fs::path& partialPath() const { return mTemp; }
  void close()
  {
    if (mFile) {
      mFile->Close();
      mFile.reset();
    }
  }
  void finish()
  {
    close();
    require(!fs::exists(mPath) && !fs::is_symlink(mPath), "Output appeared during processing");
    fs::rename(mTemp, mPath);
    mDone = true;
  }

 private:
  fs::path mPath, mTemp;
  std::unique_ptr<TFile> mFile;
  bool mDone = false;
};
} // namespace o2::rich::reco
#endif
