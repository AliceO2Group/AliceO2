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

#ifdef __CLING__

#pragma link off all globals;
#pragma link off all classes;
#pragma link off all functions;

#pragma link C++ class o2::dataformats::FilteredRecoTF + ;
#pragma link C++ class o2::dataformats::FilteredRecoTF::Header + ;
#pragma link C++ class std::vector < o2::dataformats::FilteredRecoTF> + ;

#pragma link C++ class o2::globaltracking::TrackTuneParams + ;
#pragma link C++ class o2::conf::ConfigurableParamHelper < o2::globaltracking::TrackTuneParams> + ;

#pragma link C++ class o2::dataformats::CosmicTPCCluster + ;
#pragma link C++ class std::vector < o2::dataformats::CosmicTPCCluster> + ;
#pragma link C++ class o2::dataformats::CosmicITSCluster + ;
#pragma link C++ class std::vector < o2::dataformats::CosmicITSCluster> + ;
#pragma link C++ class o2::dataformats::CosmicTOFCluster + ;
#pragma link C++ class std::vector < o2::dataformats::CosmicTOFCluster> + ;
#pragma link C++ class o2::dataformats::CosmicTRDTracklet + ;
#pragma link C++ class std::vector < o2::dataformats::CosmicTRDTracklet> + ;
#pragma link C++ class o2::dataformats::TrackCosmicsExtended + ;
#pragma link C++ class std::vector < o2::dataformats::TrackCosmicsExtended> + ;
#pragma link C++ class o2::dataformats::CosmicsTFInfo + ;

#pragma link C++ class o2::dataformats::V0TPCCluster + ;
#pragma link C++ class std::vector < o2::dataformats::V0TPCCluster> + ;
#pragma link C++ class o2::dataformats::V0ITSCluster + ;
#pragma link C++ class std::vector < o2::dataformats::V0ITSCluster> + ;
#pragma link C++ class o2::dataformats::V0TOFCluster + ;
#pragma link C++ class std::vector < o2::dataformats::V0TOFCluster> + ;
#pragma link C++ class o2::dataformats::V0TRDTracklet + ;
#pragma link C++ class std::vector < o2::dataformats::V0TRDTracklet> + ;
#pragma link C++ class o2::dataformats::V0Prong + ;
#pragma link C++ class o2::dataformats::TrackV0Extended + ;
#pragma link C++ class std::vector < o2::dataformats::TrackV0Extended> + ;
#pragma link C++ class o2::dataformats::V0sTFInfo + ;

#endif
