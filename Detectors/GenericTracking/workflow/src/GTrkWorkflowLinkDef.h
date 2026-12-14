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

#pragma link C++ class o2::gtrk::RecoSettings + ;
#pragma link C++ class o2::gtrk::RecoParam < o2::gtrk::detectors::ITS> + ;
#pragma link C++ class o2::gtrk::RecoParam < o2::gtrk::detectors::MFT> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::RecoParam < o2::gtrk::detectors::ITS>, o2::gtrk::RecoSettings> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::RecoParam < o2::gtrk::detectors::MFT>, o2::gtrk::RecoSettings> + ;
#ifdef ENABLE_UPGRADES
#pragma link C++ class o2::gtrk::RecoParam < o2::gtrk::detectors::ITS3> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::RecoParam < o2::gtrk::detectors::ITS3>, o2::gtrk::RecoSettings> + ;
#pragma link C++ class o2::gtrk::RecoParam < o2::gtrk::detectors::TRKFT3> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::RecoParam < o2::gtrk::detectors::TRKFT3>, o2::gtrk::RecoSettings> + ;
#pragma link C++ class o2::gtrk::RecoParam < o2::gtrk::detectors::TRKFT3TOF> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::RecoParam < o2::gtrk::detectors::TRKFT3TOF>, o2::gtrk::RecoSettings> + ;
#pragma link C++ class o2::gtrk::PrimaryVertexSettings + ;
#pragma link C++ class o2::gtrk::PVertexParam < o2::gtrk::detectors::TRKFT3> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::PVertexParam < o2::gtrk::detectors::TRKFT3>, o2::gtrk::PrimaryVertexSettings> + ;
#pragma link C++ class o2::gtrk::PVertexParam < o2::gtrk::detectors::TRKFT3TOF> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::PVertexParam < o2::gtrk::detectors::TRKFT3TOF>, o2::gtrk::PrimaryVertexSettings> + ;
#pragma link C++ class o2::gtrk::SecondaryVertexSettings + ;
#pragma link C++ class o2::gtrk::SVertexParam < o2::gtrk::detectors::TRKFT3> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::SVertexParam < o2::gtrk::detectors::TRKFT3>, o2::gtrk::SecondaryVertexSettings> + ;
#pragma link C++ class o2::gtrk::SVertexParam < o2::gtrk::detectors::TRKFT3TOF> + ;
#pragma link C++ class o2::conf::ConfigurableParamPromoter < o2::gtrk::SVertexParam < o2::gtrk::detectors::TRKFT3TOF>, o2::gtrk::SecondaryVertexSettings> + ;
#endif
#pragma link C++ class o2::gtrk::workflow::ClusterShapeBand + ;

#endif
