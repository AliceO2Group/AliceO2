// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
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

#pragma link C++ class o2::align::DerivativeContext + ;
#pragma link C++ class o2::align::DOFSet + ;
#pragma link C++ class o2::align::RigidBodyDOFSet + ;
#pragma link C++ class o2::align::LegendreDOFSet + ;
#pragma link C++ class o2::align::InextensionalDOFSet + ;
#pragma link C++ class o2::align::TPCVDriftDOFSet + ;
#pragma link C++ class o2::align::MeanVertexDOFSet + ;
#pragma link C++ class o2::align::Volume + ;
#pragma link C++ class o2::align::Constraint + ;

#pragma link C++ class o2::align::Label + ;
#pragma link C++ class std::map < int, unsigned int> + ;
#pragma link C++ class std::map < int, std::string> + ;
#pragma link C++ class std::map < std::string, int> + ;
#pragma link C++ class std::map < int, std::vector < double>> + ;

#pragma link C++ class o2::align::Measurement + ;
#pragma link C++ class o2::align::FrameInfoExt + ;
#pragma link C++ class o2::align::FitInfo + ;
#pragma link C++ class o2::align::Track + ;
#pragma link C++ class o2::align::TrackSlopes + ;
#pragma link C++ class o2::align::DbgPoint + ;
#pragma link C++ class std::vector < o2::align::DbgPoint> + ;
#pragma link C++ class o2::align::DbgTrack + ;

#pragma link C++ class o2::align::TimeSlot + ;
#pragma link C++ class std::vector < o2::align::TimeSlot> + ;
#pragma link C++ class o2::align::TimeSlotsSet + ;
#pragma link C++ class o2::align::ProcessingStats + ;

#pragma link C++ class o2::align::Params + ;
#pragma link C++ class o2::conf::ConfigurableParamHelper < o2::align::Params> + ;

// #pragma link C++ class std::vector < o2::track::TrackParametrization < double>> + ;

#endif
