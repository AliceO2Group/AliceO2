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

#define BOOST_TEST_MODULE Test Framework AODMerger
#define BOOST_TEST_MAIN
#define BOOST_TEST_DYN_LINK

#include <boost/test/unit_test.hpp>
#include <TBranch.h>
#include <TFile.h>
#include <TSystem.h>
#include <TTree.h>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <sys/wait.h>

namespace
{
using Edit = std::function<void(TTree&)>;

// Write a folder with an empty tree and a tree with an index column, one with a
// variable size and a plain one, in several baskets. The edit is applied before
// the tree is written.
void writeDF(TFile& file, const char* name, int rows, Edit const& edit = {})
{
  file.mkdir(name)->cd();
  TTree empty("O2empty", "O2empty");
  float value = 0;
  empty.Branch("fValue", &value, "fValue/F");
  empty.Write();

  TTree tree("O2track", "O2track");
  int index = 0;
  int size = 0;
  int mothers[3] = {0, 0, 0};
  tree.Branch("fIndexCollisions", &index, "fIndexCollisions/I", 4000);
  tree.Branch("fIndexArray_Mothers_size", &size, "fIndexArray_Mothers_size/I", 4000);
  tree.Branch("fIndexArray_Mothers", mothers, "fIndexArray_Mothers[fIndexArray_Mothers_size]/I", 4000);
  tree.Branch("fValue", &value, "fValue/F", 4000);
  for (int i = 0; i < rows; ++i) {
    index = i / 10;
    size = i % 4;
    value = i;
    tree.Fill();
  }
  tree.FlushBaskets();
  if (edit) {
    edit(tree);
  }
  tree.Write();
}

// Merge the file into one folder, return the exit code of the merger.
int merge(const char* input, const char* output)
{
  std::ofstream("test_AODMerger.txt") << input << "\n";
  auto const& suite = boost::unit_test::framework::master_test_suite();
  BOOST_REQUIRE(suite.argc > 1);
  int status = std::system(Form("\"%s\" --input test_AODMerger.txt --output %s --max-size 1000000000", suite.argv[1], output));
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

Long64_t entries(const char* fileName, const char* tree)
{
  std::unique_ptr<TFile> file(TFile::Open(fileName));
  auto* merged = file->Get<TTree>(tree);
  return merged ? merged->GetEntries() : -1;
}
} // namespace

BOOST_AUTO_TEST_CASE(HealthyInput)
{
  {
    TFile file("test_AODMerger_healthy.root", "RECREATE");
    writeDF(file, "DF_1", 5000);
    writeDF(file, "DF_2", 0);
    writeDF(file, "DF_3", 3000);
  }
  BOOST_CHECK_EQUAL(merge("test_AODMerger_healthy.root", "test_AODMerger_healthy_out.root"), 0);
  BOOST_CHECK_EQUAL(entries("test_AODMerger_healthy_out.root", "DF_1/O2track"), 8000);
}

BOOST_AUTO_TEST_CASE(LostBasket)
{
  {
    TFile file("test_AODMerger_lost.root", "RECREATE");
    writeDF(file, "DF_1", 5000);
    writeDF(file, "DF_2", 5000, [](TTree& tree) {
      // As left by a fast copy which could not read the basket
      auto* branch = tree.GetBranch("fIndexArray_Mothers");
      BOOST_REQUIRE(branch->GetWriteBasket() > 1);
      branch->GetBasketBytes()[0] = 0;
    });
  }
  BOOST_CHECK_EQUAL(merge("test_AODMerger_lost.root", "test_AODMerger_lost_out.root"), 6);
  BOOST_CHECK(gSystem->AccessPathName("test_AODMerger_lost_out.root")); // true if it does not exist
}

BOOST_AUTO_TEST_CASE(MissingColumn)
{
  {
    TFile file("test_AODMerger_column.root", "RECREATE");
    for (int df = 1; df <= 2; ++df) {
      file.mkdir(Form("DF_%d", df))->cd();
      // Above the 10 MB needed for the fast copy, which cannot add to a tree with other columns
      TTree tree("O2trackextra", "O2trackextra");
      float values[64] = {0};
      float last = 0;
      tree.Branch("fValues", values, "fValues[64]/F");
      if (df == 1) {
        tree.Branch("fLast", &last, "fLast/F");
      }
      for (int i = 0; i < 50000; ++i) {
        tree.Fill();
      }
      tree.Write();
    }
  }
  BOOST_CHECK_EQUAL(merge("test_AODMerger_column.root", "test_AODMerger_column_out.root"), 6);
  BOOST_CHECK(gSystem->AccessPathName("test_AODMerger_column_out.root"));
}
