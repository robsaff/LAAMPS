// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_property_atom_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "memory_kokkos.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixPropertyAtomKokkos::FixPropertyAtomKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixPropertyAtom(lmp, narg, arg)
{
  atomKK = (AtomKokkos *) atom;
  kokkosable = 1;

  dvector_flag = 0;
  ivector_flag = 0;
  darray_flag = 0;
  iarray_flag = 0;
  for (int nv = 0; nv < nvalue; nv++) {
    if (styles[nv] == IVEC) ivector_flag = 1;
    if (styles[nv] == DVEC) dvector_flag = 1;
    if (styles[nv] == IARRAY) iarray_flag = 1;
    if (styles[nv] == DARRAY) darray_flag = 1;
  }
}

/* ---------------------------------------------------------------------- */

void FixPropertyAtomKokkos::post_constructor()
{
  atomKK->update_property_atom();

  FixPropertyAtom::post_constructor();
}

/* ---------------------------------------------------------------------- */

FixPropertyAtomKokkos::~FixPropertyAtomKokkos()
{
  // deallocate per-atom vectors in Atom class
  // set ptrs to a null pointer, so they no longer exist for Atom class

  for (int nv = 0; nv < nvalue; nv++) {
    if (styles[nv] == MOLECULE) {
      atom->molecule_flag = 0;
      memoryKK->destroy_kokkos(atomKK->k_molecule,atom->molecule);
      atom->molecule = nullptr;
    } else if (styles[nv] == CHARGE) {
      atom->q_flag = 0;
      memoryKK->destroy_kokkos(atomKK->k_q,atom->q);
      atom->q = nullptr;
    } else if (styles[nv] == RMASS) {
      atom->rmass_flag = 0;
      memoryKK->destroy_kokkos(atomKK->k_rmass,atom->rmass);
      atom->rmass = nullptr;
    }
  }

  atomKK->update_property_atom();
}

/* ----------------------------------------------------------------------
   allocate atom-based arrays
   initialize new values to 0,
   since AtomVec class won't do it as atoms are added,
   e.g. in create_atom() or data_atom()
------------------------------------------------------------------------- */

void FixPropertyAtomKokkos::grow_arrays(int nmax)
{
  for (int nv = 0; nv < nvalue; nv++) {
    if (styles[nv] == MOLECULE) {
      atomKK->sync(Device,MOLECULE_MASK);
      atomKK->modified(Device,MOLECULE_MASK);
      memoryKK->grow_kokkos(atomKK->k_molecule,atom->molecule,nmax,"atom:molecule");
      atomKK->sync(Host,MOLECULE_MASK);
    } else if (styles[nv] == CHARGE) {
      atomKK->sync(Device,Q_MASK);
      atomKK->modified(Device,Q_MASK);
      memoryKK->grow_kokkos(atomKK->k_q,atom->q,nmax,"atom:q");
      atomKK->sync(Host,Q_MASK);
    } else if (styles[nv] == RMASS) {
      atomKK->sync(Device,RMASS_MASK);
      atomKK->modified(Device,RMASS_MASK);
      memoryKK->grow_kokkos(atomKK->k_rmass,atom->rmass,nmax,"atom:rmass");
      atomKK->sync(Host,RMASS_MASK);
    } else if (styles[nv] == TEMPERATURE) {
      memory->grow(atom->temperature, nmax, "atom:temperature");
      size_t nbytes = (nmax - nmax_old) * sizeof(double);
      memset(&atom->temperature[nmax_old], 0, nbytes);
    } else if (styles[nv] == HEATFLOW) {
      memory->grow(atom->heatflow, nmax, "atom:heatflow");
      size_t nbytes = (nmax - nmax_old) * sizeof(double);
      memset(&atom->heatflow[nmax_old], 0, nbytes);
    } else if (styles[nv] == IVEC) {
      atomKK->sync(Device,IVECTOR_MASK);
      atomKK->modified(Device,IVECTOR_MASK);
      memoryKK->grow_kokkos(atomKK->k_ivector,atom->ivector,atomKK->k_ivector.extent(0),nmax,
                          "atom:ivector");
      atomKK->sync(Host,IVECTOR_MASK);
    } else if (styles[nv] == DVEC) {
      atomKK->sync(Device,DVECTOR_MASK);
      atomKK->modified(Device,DVECTOR_MASK);
      memoryKK->grow_kokkos(atomKK->k_dvector,atom->dvector,atomKK->k_dvector.extent(0),nmax,
                          "atom:dvector");
      atomKK->sync(Host,DVECTOR_MASK);
    } else if (styles[nv] == IARRAY) {
      atomKK->sync(Device,IARRAY_MASK);
      atomKK->modified(Device,IARRAY_MASK);

      for(std::size_t i = 0; i < atomKK->k_iarray.size(); i++) {
        auto name = fmt::format("atom:iarray[{}]", i);
        memoryKK->grow_kokkos(atomKK->k_iarray[i], atom->iarray[i], nmax, atomKK->k_iarray[i].extent(1), name.c_str());
      }
      atomKK->sync(Host,IARRAY_MASK);
    } else if (styles[nv] == DARRAY) {
      atomKK->sync(Device,DARRAY_MASK);
      atomKK->modified(Device,DARRAY_MASK);

      for(std::size_t i = 0; i < atomKK->k_darray.size(); i++) {
        auto name = fmt::format("atom:darray[{}]", i);
        memoryKK->grow_kokkos(atomKK->k_darray[i], atom->darray[i], nmax, atomKK->k_darray[i].extent(1), name.c_str());
      }
      atomKK->sync(Host,DARRAY_MASK);
    }
  }
  nmax_old = nmax;
}

/* ---------------------------------------------------------------------- */

void FixPropertyAtomKokkos::sync(ExecutionSpace space, unsigned int mask)
{
  if (space == Device) {
    if (molecule_flag && (mask & MOLECULE_MASK)) atomKK->k_molecule.sync<LMPDeviceType>();
    if (q_flag && (mask & Q_MASK)) atomKK->k_q.sync<LMPDeviceType>();
    if (rmass_flag && (mask & RMASS_MASK)) {atomKK->k_rmass.sync<LMPDeviceType>();}
    if (dvector_flag && (mask & DVECTOR_MASK)) atomKK->k_dvector.sync<LMPDeviceType>();
    if (ivector_flag && (mask & IVECTOR_MASK)) atomKK->k_ivector.sync<LMPDeviceType>();
    if (darray_flag && (mask & DARRAY_MASK))
      for(auto & kda : atomKK->k_darray) kda.sync<LMPDeviceType>();
    if (iarray_flag && (mask & IARRAY_MASK))
      for(auto & kia : atomKK->k_iarray) kia.sync<LMPDeviceType>();
  } else {
    if (molecule_flag && (mask & MOLECULE_MASK)) atomKK->k_molecule.sync<LMPHostType>();
    if (q_flag && (mask & Q_MASK)) atomKK->k_q.sync<LMPHostType>();
    if (rmass_flag && (mask & RMASS_MASK)) atomKK->k_rmass.sync<LMPHostType>();
    if (dvector_flag && (mask & DVECTOR_MASK)) atomKK->k_dvector.sync<LMPHostType>();
    if (ivector_flag && (mask & IVECTOR_MASK)) atomKK->k_ivector.sync<LMPHostType>();
    if (darray_flag && (mask & DARRAY_MASK))
      for(auto & kda : atomKK->k_darray) kda.sync<LMPHostType>();
    if (iarray_flag && (mask & IARRAY_MASK))
      for(auto & kia : atomKK->k_iarray) kia.sync<LMPHostType>();
  }
}

/* ---------------------------------------------------------------------- */

void FixPropertyAtomKokkos::sync_overlapping_device(ExecutionSpace space, unsigned int mask)
{
  if (space == Device) {
    if ((mask & MOLECULE_MASK) && atomKK->k_molecule.need_sync<LMPDeviceType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_tagint_1d>(atomKK->k_molecule,space);
    if ((mask & Q_MASK) && atomKK->k_q.need_sync<LMPDeviceType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_float_1d>(atomKK->k_q,space);
    if ((mask & RMASS_MASK) && atomKK->k_rmass.need_sync<LMPDeviceType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_float_1d>(atomKK->k_rmass,space);
    if ((mask & DVECTOR_MASK) && atomKK->k_dvector.need_sync<LMPDeviceType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_float_2d>(atomKK->k_dvector,space);
    if ((mask & IVECTOR_MASK) && atomKK->k_ivector.need_sync<LMPDeviceType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_int_2d>(atomKK->k_ivector,space);
    if (mask & DARRAY_MASK)
      for(auto & kda : atomKK->k_darray)
        if(kda.need_sync<LMPDeviceType>()) atomKK->avecKK->perform_async_copy<DAT::tdual_float_2d>(kda,space);
    if (mask & IARRAY_MASK)
      for(auto & kia : atomKK->k_iarray)
        if(kia.need_sync<LMPDeviceType>()) atomKK->avecKK->perform_async_copy<DAT::tdual_int_2d>(kia,space);
  } else {
    if ((mask & MOLECULE_MASK) && atomKK->k_molecule.need_sync<LMPHostType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_tagint_1d>(atomKK->k_molecule,space);
    if ((mask & Q_MASK) && atomKK->k_q.need_sync<LMPHostType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_float_1d>(atomKK->k_q,space);
    if ((mask & RMASS_MASK) && atomKK->k_rmass.need_sync<LMPHostType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_float_1d>(atomKK->k_rmass,space);
    if ((mask & DVECTOR_MASK) && atomKK->k_dvector.need_sync<LMPHostType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_float_2d>(atomKK->k_dvector,space);
    if ((mask & IVECTOR_MASK) && atomKK->k_ivector.need_sync<LMPHostType>())
      atomKK->avecKK->perform_async_copy<DAT::tdual_int_2d>(atomKK->k_ivector,space);
    if (mask & DARRAY_MASK)
      for(auto & kda : atomKK->k_darray)
        if(kda.need_sync<LMPHostType>()) atomKK->avecKK->perform_async_copy<DAT::tdual_float_2d>(kda,space);
    if (mask & IARRAY_MASK)
      for(auto & kia : atomKK->k_iarray)
        if(kia.need_sync<LMPHostType>()) atomKK->avecKK->perform_async_copy<DAT::tdual_int_2d>(kia,space);
  }
}

/* ---------------------------------------------------------------------- */

void FixPropertyAtomKokkos::modified(ExecutionSpace space, unsigned int mask)
{
  if (space == Device) {
    if (molecule_flag && (mask & MOLECULE_MASK)) atomKK->k_molecule.modify<LMPDeviceType>();
    if (q_flag && (mask & Q_MASK)) atomKK->k_q.modify<LMPDeviceType>();
    if (rmass_flag && (mask & RMASS_MASK)) atomKK->k_rmass.modify<LMPDeviceType>();
    if (dvector_flag && (mask & DVECTOR_MASK)) atomKK->k_dvector.modify<LMPDeviceType>();
    if (ivector_flag && (mask & IVECTOR_MASK)) atomKK->k_ivector.modify<LMPDeviceType>();
    if (darray_flag && (mask & DARRAY_MASK))
      for(auto & kda : atomKK->k_darray) kda.modify<LMPDeviceType>();
    if (iarray_flag && (mask & IARRAY_MASK))
      for(auto & kia : atomKK->k_iarray) kia.modify<LMPDeviceType>();
  } else {
    if (molecule_flag && (mask & MOLECULE_MASK)) atomKK->k_molecule.modify<LMPHostType>();
    if (q_flag && (mask & Q_MASK)) atomKK->k_q.modify<LMPHostType>();
    if (rmass_flag && (mask & RMASS_MASK)) atomKK->k_rmass.modify<LMPHostType>();
    if (dvector_flag && (mask & DVECTOR_MASK)) atomKK->k_dvector.modify<LMPHostType>();
    if (ivector_flag && (mask & IVECTOR_MASK)) atomKK->k_ivector.modify<LMPHostType>();
    if (darray_flag && (mask & DARRAY_MASK))
      for(auto & kda : atomKK->k_darray) kda.modify<LMPHostType>();
    if (iarray_flag && (mask & IARRAY_MASK))
      for(auto & kia : atomKK->k_iarray) kia.modify<LMPHostType>();
  }
}
