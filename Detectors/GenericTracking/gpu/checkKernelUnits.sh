#!/bin/bash
# Copyright 2019-2020 CERN and copyright holders of ALICE O2.
# See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
# All rights not expressly granted are reserved.
#
# This software is distributed under the terms of the GNU General Public
# License v3 (GPL Version 3), copied verbatim in the file "COPYING".
#
# In applying this license CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization
# or submit itself to any jurisdiction.

# The kernel list against a device library's objects (GTrkKernels.cmake): a
# kernel unit defines one launcher (forEach, launchGrid), calls none and holds
# one kernel of GenericTracking's; every other unit defines no launcher and
# holds no such kernel; every launcher defined is called, and defined once. A
# missing one fails the library's link already.
#
#   checkKernelUnits.sh <object>...

export LC_ALL=C
launcher='^_ZN2o24gtrk3gpu[0-9]+[a-z]+10algorithms(7forEach|10launchGrid)I'
status=0
defined=()
needed=()
for object in "$@"; do
  symbols=$(nm "$object") || { echo "nm failed on $object"; exit 1; }
  mapfile -t own < <(awk '$2 ~ /^[WT]$/ {print $3}' <<<"$symbols" | grep -E "$launcher" | sort -u)
  mapfile -t calls < <(awk '$1 == "U" {print $2}' <<<"$symbols" | grep -E "$launcher" | sort -u)
  # a kernel's host stub, a function named after it: nvcc's __device_stub__Z<kernel>, HIP's <scope>__device_stub__<name>
  # (a compiler's split parts, <stub>.cold, are the same stub)
  kernels=$(awk '$(NF - 1) ~ /^[Tt]$/ {print $NF}' <<<"$symbols" | grep -E '__device_stub__ZN2o24gtrk|^_ZN2o24gtrk.*__device_stub__' | sed 's/\..*$//' | sort -u | grep -c .)
  if ((${#own[@]} > 1)); then
    echo "$object defines ${#own[@]} launchers"
    status=1
  elif ((${#own[@]} == 1)); then
    if ((${#calls[@]} > 0)); then
      echo "$object, a kernel unit, calls launchers"
      status=1
    fi
    if ((kernels != 1)); then
      echo "$object, a kernel unit, holds $kernels kernels of GenericTracking's"
      status=1
    fi
  elif ((kernels != 0)); then
    echo "$object holds $kernels kernels of GenericTracking's outside a kernel unit"
    status=1
  fi
  defined+=("${own[@]}")
  needed+=("${calls[@]}")
done
if ((${#defined[@]} == 0)); then
  echo "no launcher defined in $# objects"
  exit 1
fi
doubled=$(printf '%s\n' "${defined[@]}" | sort | uniq -d)
surplus=$(comm -23 <(printf '%s\n' "${defined[@]}" | sort -u) <(printf '%s\n' "${needed[@]}" | sort -u))
missing=$(comm -13 <(printf '%s\n' "${defined[@]}" | sort -u) <(printf '%s\n' "${needed[@]}" | sort -u))
if [[ -n $doubled ]]; then
  echo "launchers defined by more than one kernel unit:"
  c++filt <<<"$doubled"
  status=1
fi
if [[ -n $surplus ]]; then
  echo "listed kernels no orchestration unit launches (lines to remove):"
  c++filt <<<"$surplus"
  status=1
fi
if [[ -n $missing ]]; then
  echo "launches without a listed kernel (lines to add):"
  c++filt <<<"$missing"
  status=1
fi
((status == 0)) && echo "${#defined[@]} launchers, each defined once by its own kernel unit and called"
exit $status
