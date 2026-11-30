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

//
// Created by Sandro Wenzel on 11.08.22.
//

#ifndef O2_O2DATABASEPDG_H
#define O2_O2DATABASEPDG_H

#include <cmath>
#include <string>
#include "TDatabasePDG.h"
#include "TParticlePDG.h"
#include "SimulationDataFormat/MonopoleParticles.h"

namespace o2
{

// An ALICE specific extension of ROOT's TDatabasePDG
//
// By using O2DatabasePDG::Instance() in our code instead of TDatabasePDG::Instance(), correct initialization
// is guaranteed. Alternatively, a static function is exposed with which particles can be added to TDatabasePDG objects
// directly.
class O2DatabasePDG
{
  //
 public:
  static TDatabasePDG* Instance()
  {
    // adds the ALICE particles to TDatabasePDG on first use.
    // Initialisation is done through a local static database to make the Instance() function thread-safe
    static TDatabasePDG* db = [] {
      auto db = TDatabasePDG::Instance();
      addALICEParticles(db);
      return db;
    }();
    return db;
  }

  // adds ALICE particles to a given TDatabasePDG instance
  // monopoleMass is the mass of all monopole species in GeV; it has to match
  // G4Params.monopoleMass or the generator and the transport will disagree
  // To fix: all quantities in the MCTrack dependent from GetMass() will get the default 100 GeV.
  //         A possible fix would be to stop deriving the masses from the compiled-in table,
  //         or a better solution should be found in the future
  static void addALICEParticles(TDatabasePDG* db = TDatabasePDG::Instance(),
                                double monopoleMass = getMonopoleMass());
  static void addParticlesFromExternalFile(TDatabasePDG* db);

  // mass of all monopole species in GeV used when they get registered; since TDatabasePDG
  // keeps the first registration of a PDG code, it has to be set before the first
  // Instance() or addALICEParticles() call, which hasMonopoleMass() can verify
  static double getMonopoleMass() { return sMonopoleMass; }
  static void setMonopoleMass(double monopoleMass) { sMonopoleMass = monopoleMass; }

  // true if all monopole species are registered with the given mass in GeV; TDatabasePDG
  // keeps the first registration, so an earlier call with another mass makes this false
  static bool hasMonopoleMass(TDatabasePDG* db, double monopoleMass)
  {
    for (int pdg : {o2::sim::MonopolePdgSymm, -o2::sim::MonopolePdgSymm, o2::sim::MonopolePdgAsymm, -o2::sim::MonopolePdgAsymm}) {
      const auto* particle = db->GetParticle(pdg);
      if (particle == nullptr || std::abs(particle->Mass() - monopoleMass) > 1.e-6 * monopoleMass) {
        return false;
      }
    }
    return true;
  }

  // get particle's (if any) mass
  static Double_t MassImpl(TParticlePDG* particle, bool& success)
  {
    success = false;
    if (!particle) {
      return -1.;
    }
    success = true;
    return particle->Mass();
  }

  // Returns true for the PDG codes that Pythia8/Angantyr gives to its nucleus remnants.
  // NOTE: this is a test on the shape of the code, not proof of its origin. Geant4 uses the
  // same I = 9 slot for an excited ion whose level index it does not know (G4IonTable::
  // GetNucleusEncoding adds 9 when the excitation energy is non-zero and the level is not in
  // 1..9), so transport can hand us codes that match this test and are not remnants at all.
  // That is why Mass() below only uses the remnant formula once the database has nothing for
  // the code and nothing for its ground state, and why L = 0 is required here: the formula
  // counts nucleons only, so it would miss the Lambda mass of a hypernucleus entirely.
  static bool isNucleusRemnantCode(int pdg)
  {
    const int abspdg = pdg < 0 ? -pdg : pdg;
    return abspdg >= IONBASELOW && abspdg <= IONBASEHIGH && abspdg % 10 == 9 &&
           (abspdg / 10000000) % 10 == 0;
  }

  // Z and A encoded in a +-10LZZZAAA9 nucleus remnant code; both 0 for any other code
  static void nucleusRemnantZA(int pdg, int& Z, int& A)
  {
    Z = A = 0;
    if (!isNucleusRemnantCode(pdg)) {
      return;
    }
    const int code = (pdg < 0 ? -pdg : pdg) / 10;
    A = code % 1000;
    Z = (code / 1000) % 1000;
  }

  // Mass in GeV of a nucleus remnant as the sum of the free nucleon masses, Z * m_p +
  // (A - Z) * m_n; -1 if pdg is not a remnant code or the nucleon masses are unavailable.
  // For anything that does have a ground state, Mass() prefers that ground state, which also accounts for the
  // binding energy this sum ignores: Angantyr gives its remnant the mass A * m_beam/A_beam
  // (the spectator nucleons keep the effective, bound nucleon mass of the beam, measured as
  // 11.17438 GeV for a Z=6, A=12 remnant of an O-16 beam), so this sum sits about 0.8 %
  // high. Where the table does have a ground state it is the closer of the two, which is
  // why Mass() prefers it.
  static Double_t nucleusRemnantMass(int pdg, TDatabasePDG* db = O2DatabasePDG::Instance())
  {
    int Z = 0, A = 0;
    nucleusRemnantZA(pdg, Z, A);
    if (A < 1 || Z > A) {
      return -1.;
    }
    const auto proton = db->GetParticle(2212);
    const auto neutron = db->GetParticle(2112);
    if (proton == nullptr || neutron == nullptr) {
      return -1.;
    }
    return Z * proton->Mass() + (A - Z) * neutron->Mass();
  }

  // determine particle to get mass for based on PDG
  static Double_t Mass(int pdg, bool& success, TDatabasePDG* db = O2DatabasePDG::Instance())
  {
    // giving priority here to value held in the database
    if (auto particle = db->GetParticle(pdg)) {
      return MassImpl(particle, success);
    }
    const int abspdg = pdg < 0 ? -pdg : pdg;
    if (abspdg < IONBASELOW || abspdg > IONBASEHIGH) {
      // not an ion, and not in the database
      return MassImpl(nullptr, success);
    }
    // an ion: try the ground state of a potential isomere state. The lookup goes through
    // |pdg| so that an anti-nucleus gets the mass of its nucleus instead of -1, which is
    // what it used to get.
    if (auto particle = db->GetParticle(abspdg / 10 * 10)) {
      return MassImpl(particle, success);
    }
    // Nothing in the table for the code or its ground state. If it looks like a Pythia8/
    // Angantyr nucleus remnant, fall back to deriving the mass from the code itself. Only
    // this last step is formula based, and it has to be: these codes are never added to
    // TDatabasePDG (see the comment in GeneratorPythia8::importParticles -- the table is
    // process wide and ROOT does not lock it, so writing to it while events are being
    // generated would race with the readers), so no lookup can ever resolve them.
    if (const auto mass = nucleusRemnantMass(pdg, db); mass > 0.) {
      success = true;
      return mass;
    }
    return MassImpl(nullptr, success);
  }

  // remove default constructor
  O2DatabasePDG() = delete;

 private:
  inline static double sMonopoleMass = o2::sim::MonopoleMassDefaultGeV;
  static constexpr int IONBASELOW{1000000000};
  static constexpr int IONBASEHIGH{1099999999};
};

// by keeping this inline, we can use it in other parts of the code, for instance Framework or Analysis,
// without needing to link against this library
inline void O2DatabasePDG::addALICEParticles(TDatabasePDG* db, double monopoleMass)
{
  //
  // Add ALICE particles to the ROOT PDG data base
  // Code has been taken from AliRoot
  const Int_t kspe = 50000000;

  // PDG nuclear states are 10-digit numbers
  // 10LZZZAAAI e.g. deuteron is
  // 1000010020
  const Int_t kion = 1000000000;

  /*
  const Double_t kAu2Gev=0.9314943228;
*/

  const Double_t khSlash = 1.0545726663e-27;
  const Double_t kErg2Gev = 1 / 1.6021773349e-3;
  const Double_t khShGev = khSlash * kErg2Gev;
  const Double_t kYear2Sec = 3600 * 24 * 365.25;

  // Heavy-flavour particles

  // χc1(3872) aka X(3872), taken from PDG 2022 (https://pdg.lbl.gov/2022/listings/rpp2022-list-chi-c1-3872.pdf)
  db->AddParticle("Chi_c1(3872)", "Chi_c1(3872)", 3.87165, kFALSE, 0, 0, "CCBarMeson", 9920443);

  //
  // Bottom mesons
  // mass and life-time from PDG
  //
  db->AddParticle("Upsilon(3S)", "Upsilon(3S)", 10.3552, kTRUE,
                  0, 0, "Bottonium", 200553);

  // QCD diffractive states
  db->AddParticle("rho_diff0", "rho_diff0", 0, kTRUE,
                  0, 0, "QCD diffr. state", 9900110);
  db->AddParticle("pi_diffr+", "pi_diffr+", 0, kTRUE,
                  0, 3, "QCD diffr. state", 9900210);
  db->AddParticle("omega_di", "omega_di", 0, kTRUE,
                  0, 0, "QCD diffr. state", 9900220);
  db->AddParticle("phi_diff", "phi_diff", 0, kTRUE,
                  0, 0, "QCD diffr. state", 9900330);
  db->AddParticle("J/psi_di", "J/psi_di", 0, kTRUE,
                  0, 0, "QCD diffr. state", 9900440);
  db->AddParticle("n_diffr0", "n_diffr0", 0, kTRUE,
                  0, 0, "QCD diffr. state", 9902110);
  db->AddParticle("p_diffr+", "p_diffr+", 0, kTRUE,
                  0, 3, "QCD diffr. state", 9902210);

  // From Herwig
  db->AddParticle("PSID    ", " ", 3.7699, kFALSE, 0.0, 0, "meson", 30443);

  db->AddParticle("A_00    ", " ", 0.9960, kFALSE, 0.0, 0, "meson", 9000111);
  db->AddParticle("A_0+    ", " ", 0.9960, kFALSE, 0.0, +3, "meson", 9000211);
  db->AddParticle("A_0-    ", " ", 0.9960, kFALSE, 0.0, -3, "meson", -9000211);

  //db->AddParticle("F0P0    ", " ", 0.9960, kFALSE, 0.0, 0, "meson",  9010221);

  db->AddParticle("KDL_2+  ", " ", 1.773, kFALSE, 0.0, +3, "meson", 10325);
  db->AddParticle("KDL_2-  ", " ", 1.773, kFALSE, 0.0, -3, "meson", -10325);

  db->AddParticle("KDL_20  ", " ", 1.773, kFALSE, 0.0, 0, "meson", 10315);
  db->AddParticle("KDL_2BR0", " ", 1.773, kFALSE, 0.0, 0, "meson", -10315);

  db->AddParticle("PI_2+   ", " ", 1.670, kFALSE, 0.0, +3, "meson", 10215);
  db->AddParticle("PI_2-   ", " ", 1.670, kFALSE, 0.0, -3, "meson", -10215);
  db->AddParticle("PI_20   ", " ", 1.670, kFALSE, 0.0, 0, "meson", 10115);

  db->AddParticle("KD*+    ", " ", 1.717, kFALSE, 0.0, +3, "meson", 30323);
  db->AddParticle("KD*-    ", " ", 1.717, kFALSE, 0.0, -3, "meson", -30323);

  db->AddParticle("KD*0    ", " ", 1.717, kFALSE, 0.0, 0, "meson", 30313);
  db->AddParticle("KDBR*0  ", " ", 1.717, kFALSE, 0.0, 0, "meson", -30313);

  db->AddParticle("RHOD+   ", " ", 1.700, kFALSE, 0.0, +3, "meson", 30213);
  db->AddParticle("RHOD-   ", " ", 1.700, kFALSE, 0.0, -3, "meson", -30213);
  db->AddParticle("RHOD0   ", " ", 1.700, kFALSE, 0.0, 0, "meson", 30113);

  db->AddParticle("ETA_2(L)", " ", 1.632, kFALSE, 0.0, 0, "meson", 10225);
  db->AddParticle("ETA_2(H)", " ", 1.854, kFALSE, 0.0, 0, "meson", 10335);
  db->AddParticle("OMEGA(H)", " ", 1.649, kFALSE, 0.0, 0, "meson", 30223);

  db->AddParticle("KDH_2+  ", " ", 1.816, kFALSE, 0.0, +3, "meson", 20325);
  db->AddParticle("KDH_2-  ", " ", 1.816, kFALSE, 0.0, -3, "meson", -20325);

  db->AddParticle("KDH_20  ", " ", 1.816, kFALSE, 0.0, 0, "meson", 20315);
  db->AddParticle("KDH_2BR0", " ", 1.816, kFALSE, 0.0, 0, "meson", -20315);

  db->AddParticle("KD_3+   ", " ", 1.773, kFALSE, 0.0, +3, "meson", 327);
  db->AddParticle("KD_3-   ", " ", 1.773, kFALSE, 0.0, -3, "meson", -327);

  db->AddParticle("KD_30   ", " ", 1.773, kFALSE, 0.0, 0, "meson", 317);
  db->AddParticle("KD_3BR0 ", " ", 1.773, kFALSE, 0.0, 0, "meson", -317);

  db->AddParticle("RHO_3+  ", " ", 1.691, kFALSE, 0.0, +3, "meson", 217);
  db->AddParticle("RHO_3-  ", " ", 1.691, kFALSE, 0.0, -3, "meson", -217);
  db->AddParticle("RHO_30  ", " ", 1.691, kFALSE, 0.0, 0, "meson", 117);
  db->AddParticle("OMEGA_3 ", " ", 1.667, kFALSE, 0.0, 0, "meson", 227);
  db->AddParticle("PHI_3   ", " ", 1.854, kFALSE, 0.0, 0, "meson", 337);

  db->AddParticle("CHI2P_B0", " ", 10.232, kFALSE, 0.0, 0, "meson", 110551);
  db->AddParticle("CHI2P_B1", " ", 10.255, kFALSE, 0.0, 0, "meson", 120553);
  db->AddParticle("CHI2P_B2", " ", 10.269, kFALSE, 0.0, 0, "meson", 100555);
  db->AddParticle("UPSLON4S", " ", 10.580, kFALSE, 0.0, 0, "meson", 300553);

  // BSM targeted inclusions
  // Monopoles with same electric and magnetic charge
  db->AddParticle("Monopole_symm", "Monopole_symm", monopoleMass, kTRUE, 0.0, 0, "BSM", 4110000);
  db->AddParticle("AntiMonopole_symm", "AntiMonopole_symm", monopoleMass, kTRUE, 0.0, 0, "BSM", -4110000);
  // Monopoles with opposite electric and magnetic charge
  db->AddParticle("Monopole_asymm", "Monopole_asymm", monopoleMass, kTRUE, 0.0, 0, "BSM", 4120000);
  db->AddParticle("AntiMonopole_asymm", "AntiMonopole_asymm", monopoleMass, kTRUE, 0.0, 0, "BSM", -4120000);

  // IONS
  //
  // Done by default now from Pythia6 table
  // Needed for other generators
  // So check if already defined

  /// UPDATED VALUES FROM CODATA 2018
  Int_t ionCode = kion + 10020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Deuteron", "Deuteron", 1.87561294257, kTRUE,
                    0, 3, "Ion", ionCode);
  }
  db->AddAntiParticle("AntiDeuteron", -ionCode);

  ionCode = kion + 10030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Triton", "Triton", 2.80892113298, kFALSE,
                    khShGev / (12.33 * kYear2Sec), 3, "Ion", ionCode);
  }
  db->AddAntiParticle("AntiTriton", -ionCode);

  ionCode = kion + 20030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("HE3", "HE3", 2.80839160743, kFALSE,
                    0, 6, "Ion", ionCode);
  }
  db->AddAntiParticle("AntiHE3", -ionCode);

  ionCode = kion + 20040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Alpha", "Alpha", 3.7273794066, kTRUE,
                    khShGev / (12.33 * kYear2Sec), 6, "Ion", ionCode);
  }
  db->AddAntiParticle("AntiAlpha", -ionCode);
  /// PLEASE UPDATE REGULARLY

  // Special particles
  //
  db->AddParticle("Cherenkov", "Cherenkov", 0, kFALSE,
                  0, 0, "Special", kspe + 50);
  db->AddParticle("FeedbackPhoton", "FeedbackPhoton", 0, kFALSE,
                  0, 0, "Special", kspe + 51);

  //Hyper nuclei and exotica
  ionCode = 1010010030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("HyperTriton", "HyperTriton", 2.991134, kFALSE,
                    2.5e-15, 3, "Ion", ionCode);
  }

  ionCode = -1010010030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiHyperTriton", "AntiHyperTriton", 2.991134, kFALSE,
                    2.5e-15, -3, "Ion", ionCode);
  }

  //hyper hydrogen 4 ground state
  ionCode = 1010010040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Hyperhydrog4", "Hyperhydrog4", 3.922434, kFALSE,
                    2.5e-15, 3, "Ion", ionCode);
  }
  //anti hyper hydrogen 4 ground state
  ionCode = -1010010040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiHyperhydrog4", "AntiHyperhydrog4", 3.922434, kFALSE,
                    2.5e-15, -3, "Ion", ionCode);
  }
  //hyper helium 4 ground state
  ionCode = 1010020040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Hyperhelium4", "Hyperhelium4", 3.921728, kFALSE,
                    2.5e-15, 6, "Ion", ionCode);
  }
  //anti hyper helium 4 ground state
  ionCode = -1010020040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiHyperhelium4", "AntiHyperhelium4", 3.921728, kFALSE,
                    2.5e-15, -6, "Ion", ionCode);
  }

  // Lithium 4 ground state
  ionCode = 1000030040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lithium4", "Lithium4", 3.7513, kFALSE,
                    0.003, 9, "Ion", ionCode);
  }
  // anti Lithium 4 ground state
  ionCode = -1000030040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiLithium4", "AntiLithium4", 3.7513, kFALSE,
                    0.003, -9, "Ion", ionCode);
  }

  ionCode = 1010020050;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Hyperhelium5", "Hyperhelium5", 4.839961, kFALSE,
                    2.5e-15, 6, "Ion", ionCode);
  }

  ionCode = -1010020050;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiHyperhelium5", "AntiHyperhelium5", 4.839961, kFALSE,
                    2.5e-15, -6, "Ion", ionCode);
  }

  ionCode = 1020010040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("DoubleHyperhydrogen4", "DoubleHyperhydrogen4", 4.106, kFALSE,
                    2.5e-15, 3, "Ion", ionCode);
  }

  ionCode = -1020010040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("DoubleAntiHyperhydrogen4", "DoubleAntiHyperhydrogen4", 4.106, kFALSE,
                    2.5e-15, -3, "Ion", ionCode);
  }

  // 4-Xi-He
  ionCode = 1120020040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("4XiHe", "4XiHe", 4.128, kFALSE, 4.04e-15, 3, "Ion", ionCode);
    db->AddAntiParticle("Anti4XiHe", -ionCode);
  }

  // 4-Xi-H
  ionCode = 1120010040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("4XiH", "4XiH", 4.128, kFALSE, 4.04e-15, 3, "Ion", ionCode);
    db->AddAntiParticle("Anti4XiH", -ionCode);
  }

  // hyper helium 4 sigma
  ionCode = 1110020040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Hyperhelium4sigma", "Hyperhelium4sigma", 3.995, kFALSE,
                    2.5e-15, 6, "Ion", ionCode);
  }
  // anti-hyper helium 4 sigma
  ionCode = -1110020040;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiHyperhelium4sigma", "AntiHyperhelium4sigma", 3.995, kFALSE,
                    2.5e-15, -6, "Ion", ionCode);
  }

  ionCode = 1010000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("LambdaNeutron", "LambdaNeutron", 2.054, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = -1010000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiLambdaNeutron", "AntiLambdaNeutron", 2.054, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = 1020000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Hdibaryon", "Hdibaryon", 2.23, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = -1020000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiHdibaryon", "AntiHdibaryon", 2.23, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = 1010000030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("LambdaNeutronNeutron", "LambdaNeutronNeutron", 2.99, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = -1010000030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiLambdaNeutronNeutron", "AntiLambdaNeutronNeutron", 2.99, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = 1020010020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi0Proton", "Xi0Proton", 2.248, kFALSE,
                    5e-15, 3, "Ion", ionCode);
  }

  ionCode = -1020010020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiXi0Proton", "AntiXi0Proton", 2.248, kFALSE,
                    5e-15, -3, "Ion", ionCode);
  }

  ionCode = 1030000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("OmegaProton", "OmegaProton", 2.592, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = -1030000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiOmegaProton", "AntiOmegaProton", 2.592, kFALSE,
                    2.5e-15, 0, "Special", ionCode);
  }

  ionCode = 1030010020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("OmegaNeutron", "OmegaNeutron", 2.472, kFALSE,
                    0.003, 3, "Special", ionCode);
  }

  ionCode = -1030010020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiOmegaNeutron", "AntiOmegaNeutron", 2.472, kFALSE,
                    0.003, -3, "Special", ionCode);
  }

  ionCode = 1060020020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("OmegaOmega", "OmegaOmega", 3.343, kFALSE,
                    8.01e-15, -6, "Special", ionCode);
  }

  ionCode = -1060020020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiOmegaOmega", "AntiOmegaOmega", 3.343, kFALSE,
                    8.01e-15, 6, "Special", ionCode);
  }

  ionCode = 1010010021;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda1405Proton", "Lambda1405Proton", 2.295, kFALSE,
                    0.05, 3, "Special", ionCode);
  }

  ionCode = -1010010021;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiLambda1405Proton", "AntiLambda1405Proton", 2.295, kFALSE,
                    0.05, -3, "Special", ionCode);
  }

  ionCode = 1020000021;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda1405Lambda1405", "Lambda1405Lambda1405", 2.693, kFALSE,
                    0.05, 0, "Special", ionCode);
  }

  ionCode = -1020000021;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("AntiLambda1405Lambda1405", "AntiLambda1405Lambda1405", 2.693, kFALSE,
                    0.05, 0, "Special", ionCode);
  }

  ionCode = 2010010030;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("CTriton", "CTriton", 4.162, kFALSE,
                    3.3e-12, 3, "Ion", ionCode);
    db->AddAntiParticle("AntiCTriton", -ionCode);
  }

  ionCode = 2010010020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("CDeuteron", "CDeuteron", 3.226, kFALSE,
                    3.3e-12, 3, "Ion", ionCode);
    db->AddAntiParticle("AntiCDeuteron", -ionCode);
  }

  // Special resonances

  ionCode = 9010221;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f0_980", "f0_980", 0.980, kFALSE,
                    0.07, 0, "Resonance", ionCode);
  }

  ionCode = 225;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f2_1270", "f2_1270", 1.275, kFALSE,
                    0.185, 0, "Resonance", ionCode);
  }

  // Lambda(1405)0
  ionCode = 102132;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda_1405_0", "Lambda_1405_0", 1.405, kFALSE, 0.05, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("AntiLambda_1405_0", "AntiLambda_1405_0", 1.405, kFALSE, 0.05, 0, "Resonance", -ionCode);
  }

  // Lambda(1520)0
  ionCode = 102134;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda_1520_0", "Lambda_1520_0", 1.5195, kFALSE, 0.0156, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("AntiLambda_1520_0", "AntiLambda_1520_0", 1.5195, kFALSE, 0.0156, 0, "Resonance", -ionCode);
  }

  // f1 study
  ionCode = 20223;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f1_1285", "f1_1285", 1.28210, kFALSE, 0.02420, 0, "Resonance", ionCode);
  }
  ionCode = 20333;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f1_1420", "f1_1420", 1.42640, kFALSE, 0.05490, 0, "Resonance", ionCode);
  }

  // glueball hunting
  ionCode = 225;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f2_1270", "f2_1270", 1.2754, kFALSE, 0.1858, 0, "Resonance", ionCode);
  }
  ionCode = 115;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("a2_1320", "a2_1320", 1.3182, kFALSE, 0.1078, 0, "Resonance", ionCode);
  }
  ionCode = 10221;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f0_1370", "f0_1370", 1.37, kFALSE, 0.200, 0, "Resonance", ionCode);
  }
  ionCode = 9030221;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f0_1500", "f0_1500", 1.500, kFALSE, 0.112, 0, "Resonance", ionCode);
  }
  ionCode = 10331;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f0_1710", "f0_1710", 1.710, kFALSE, 0.139, 0, "Resonance", ionCode);
  }
  ionCode = 335;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f2_1525", "f2_1525", 1.525, kFALSE, 0.073, 0, "Resonance", ionCode);
  }

  // when using hadronic rescattering in Pythia8
  ionCode = 9000221;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("f0_500", "f0_500", 0.500, kFALSE, 0.350, 0.0, "Resonance", ionCode);
  }
  ionCode = -100313;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("K*(1410)bar0", "K*(1410)bar0", 1.414, kFALSE, 0.232, 0, "Resonance", ionCode);
  }
  ionCode = 100313;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("K*(1410)0", "K*(1410)0", 1.414, kFALSE, 0.232, 0, "Resonance", ionCode);
  }
  ionCode = 100323;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("K*(1410)+", "K*(1410)+", 1.414, kFALSE, 0.232, +1, "Resonance", ionCode);
  }
  ionCode = -100323;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("K*(1410)-", "K*(1410)-", 1.414, kFALSE, 0.232, -1, "Resonance", ionCode);
  }
  ionCode = 100211;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("pi(1300)+", "pi(1300)+", 1.165, kFALSE, 0.400, +1, "Resonance", ionCode);
  }
  ionCode = -100211;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("pi(1300)-", "pi(1300)-", 1.165, kFALSE, 0.400, -1, "Resonance", ionCode);
  }
  ionCode = 202112;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("n(1440)0", "n(1440)0", 1.358, kFALSE, 0.350, 0, "Ion", ionCode);
  }
  ionCode = -202212;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("p(1440)bar-", "p(1440)bar-", 1.793, kFALSE, 0.350, -1, "Ion", ionCode);
  }
  ionCode = 202212;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("p(1440)+", "p(1440)+", 1.793, kFALSE, 0.350, 1, "Ion", ionCode);
  }

  // Xi-/+ (1820)
  ionCode = 123314;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi_Minus_1820", "Xi_Minus_1820", 1.8234, kFALSE, 0.024, -3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Xi_Plus_1820", "Xi_Plus_1820", 1.8234, kFALSE, 0.024, 3, "Resonance", -ionCode);
  }

  // Xi0 (1820)
  ionCode = 123324;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi_0_1820", "Xi_0_1820", 1.8234, kFALSE, 0.024, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Xi_0_Bar_1820", "Xi_0_Bar_1820", 1.8234, kFALSE, 0.024, 0, "Resonance", -ionCode);
  }

  // Omega(2012)- -> Xi- K0S (see PDG code convention above for Xi(1820))
  ionCode = 123334;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Omega_Minus_2012", "Omega_Minus_2012", 2.0125, kFALSE, 0.0064, -3, "Resonance", ionCode);
  }
  db->AddAntiParticle("Omega_Plus_2012", -ionCode);

  // Ps - hidden strange (s-sbar) pentaquarks

  ionCode = 9322134;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("ps_2100", "ps_2100", 2.100, kFALSE,
                    0.040, 3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("anti-ps_2100", "anti-ps_2100", 2.100, kFALSE,
                    0.040, -3, "Resonance", -ionCode);
  }

  ionCode = 9322136;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("ps_2500", "ps_2500", 2.500, kFALSE,
                    0.040, 3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("anti-ps_2500", "anti-ps_2500", 2.500, kFALSE,
                    0.040, -3, "Resonance", -ionCode);
  }

  //Additional Hidden Strangeness Pentaquarks

  //Ps +/-
  ionCode = 9322132;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_Plus_1870", "Ps_Plus_1870", 1.870, kFALSE,
                    0.10, 3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_Minus_1870", "Anti-Ps_Minus_1870", 1.870, kFALSE,
                    0.10, -3, "Resonance", -ionCode);
  }
  ionCode = 9322312;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_Plus_2065", "Ps_Plus_2065", 2.065, kFALSE,
                    0.10, 3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_Minus_2065", "Anti-Ps_Minus_2065", 2.065, kFALSE,
                    0.10, -3, "Resonance", -ionCode);
  }
  ionCode = 9323212;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_Plus_2255", "Ps_Plus_2255", 2.255, kFALSE,
                    0.10, 3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_Minus_2255", "Anti-Ps_Minus_2255", 2.255, kFALSE,
                    0.10, -3, "Resonance", -ionCode);
  }
  ionCode = 9332212;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_Plus_2455", "Ps_Plus_2455", 2.455, kFALSE,
                    0.10, 3, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_Minus_2455", "Anti-Ps_Minus_2455", 2.455, kFALSE,
                    0.10, -3, "Resonance", -ionCode);
  }

  //Ps0
  ionCode = 9322131;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_0_1870", "Ps_0_1870", 1.870, kFALSE,
                    0.10, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_0_1870", "Anti-Ps_0_1870", 1.870, kFALSE,
                    0.10, 0, "Resonance", -ionCode);
  }
  ionCode = 9322311;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_0_2065", "Ps_0_2065", 2.065, kFALSE,
                    0.10, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_0_2065", "Anti-Ps_0_2065", 2.065, kFALSE,
                    0.10, 0, "Resonance", -ionCode);
  }
  ionCode = 9323211;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_0_2255", "Ps_0_2255", 2.255, kFALSE,
                    0.10, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_0_2255", "Anti-Ps_0_2255", 2.255, kFALSE,
                    0.10, 0, "Resonance", -ionCode);
  }
  ionCode = 9332211;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Ps_0_2455", "Ps_0_2455", 2.455, kFALSE,
                    0.10, 0, "Resonance", ionCode);
  }
  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("Anti-Ps_0_2455", "Anti-Ps_0_2455", 2.455, kFALSE,
                    0.10, 0, "Resonance", -ionCode);
  }

  // Charm pentaquarks
  // Theta_c: isospin singlet with J=1/2+ (see https://arxiv.org/abs/hep-ph/0409121)
  ionCode = 9422111;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Anti-Theta_c_3100", "Anti-Theta_c_3100", 3.099, kFALSE,
                    83.e-6, 0, "Resonance", ionCode); // same width as D*+ (83 keV)
  }
  db->AddAntiParticle("Theta_c_3100", -ionCode);

  // Charm resonances not present in PYTHIA (consistent with https://github.com/AliceO2Group/O2DPG/blob/master/MC/config/PWGHF/pythia8/generator/pythia8_charmhadronic_with_decays_DResoTrigger.cfg)
  // Mesons
  ionCode = 30433;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("D*_s1_Plus_2700", "D*_s1_Plus_2700", 2.714, false, 0.122, 3, "Resonance", ionCode);
  }
  db->AddAntiParticle("D*_s1_Minus_2700", -ionCode);
  ionCode = 40433;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("D*_s1_Plus_2860", "D*_s1_Plus_2860", 2.859, false, 0.160, 3, "Resonance", ionCode);
  }
  db->AddAntiParticle("D*_s1_Minus_2860", -ionCode);
  ionCode = 437;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("D*_s3_Plus_2860", "D*_s3_Plus_2860", 2.860, false, 0.053, 3, "Resonance", ionCode);
  }
  db->AddAntiParticle("D*_s3_Minus_2860", -ionCode);

  // Baryons
  ionCode = 4325;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi_c_Plus_3055", "Xi_c_Plus_3055", 3.0559, false, 0.0078, 3, "Resonance", ionCode);
  }
  db->AddAntiParticle("Xi_c_Minus_3055", -ionCode);
  ionCode = 4326;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi_c_Plus_3080", "Xi_c_Plus_3080", 3.0772, false, 0.0036, 3, "Resonance", ionCode);
  }
  db->AddAntiParticle("Xi_c_Minus_3080", -ionCode);
  ionCode = 4315;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi_c_0_3055", "Xi_c_0_3055", 3.0590, false, 0.0064, 0, "Resonance", ionCode);
  }
  db->AddAntiParticle("Anti-Xi_c_0_3055", -ionCode);
  ionCode = 4316;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Xi_c_0_3080", "Xi_c_0_3080", 3.0799, false, 0.0056, 0, "Resonance", ionCode);
  }
  db->AddAntiParticle("Anti-Xi_c_0_3080", -ionCode);
  ionCode = 24124;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda_c_Plus_2860", "Lambda_c_Plus_2860", 2.8561, false, 0.0680, 0, "Resonance", ionCode);
  }
  db->AddAntiParticle("Anti-Lambda_c_Minus_2860", -ionCode);
  ionCode = 24126;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda_c_Plus_2880", "Lambda_c_Plus_2880", 2.8816, false, 0.0056, 0, "Resonance", ionCode);
  }
  db->AddAntiParticle("Anti-Lambda_c_Minus_2880", -ionCode);
  ionCode = 4125;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Lambda_c_Plus_2940", "Lambda_c_Plus_2940", 2.9396, false, 0.0200, 0, "Resonance", ionCode);
  }
  db->AddAntiParticle("Anti-Lambda_c_Minus_2940", -ionCode);

  // d*(2380) - dibaryon resonance

  ionCode = 900010020; //Arbitrary choice - as deuteron but with leading 9 instead of 10
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("d*_2380", "d*_2380", 2.38, kFALSE,
                    0.070, 3, "Resonance", ionCode);
  }
  db->AddAntiParticle("d*_2380_bar", -ionCode);

  //Sexaquark (uuddss): compact, neutral and stable hypothetical bound state (arxiv.org/abs/1708.08951)
  ionCode = 900000020;
  if (!db->GetParticle(ionCode)) {
    db->AddParticle("Sexaquark", "Sexaquark", 2.0, kTRUE, 0.0, 0, "Special", ionCode);
  }

  if (!db->GetParticle(-ionCode)) {
    db->AddParticle("AntiSexaquark", "AntiSexaquark", 2.0, kTRUE, 0.0, 0, "Special", -ionCode);
  }

  // lastly, add particle from the the extra text file
  addParticlesFromExternalFile(db);
}

inline void O2DatabasePDG::addParticlesFromExternalFile(TDatabasePDG* db)
{
  static bool initialized = false;
  if (!initialized) {
    // allow user to specify custom file
    if (const char* custom = std::getenv("O2_SIM_CUSTOM_PDG")) {
      // TODO: make sure this is a file
      db->ReadPDGTable(custom);
    } else if (const char* o2Root = std::getenv("O2_ROOT")) {
      // take the maintained file from O2
      auto inputExtraPDGs = std::string(o2Root) + "/share/Detectors/gconfig/data/extra_ions_pdg_table.dat";
      db->ReadPDGTable(inputExtraPDGs.c_str());
    }
    initialized = true;
  }
}

} // namespace o2

#endif //O2_O2DATABASEPDG_H
