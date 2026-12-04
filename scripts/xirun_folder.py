
#!/usr/bin/env python
# coding: utf-8

"""
Note
----
The script can be called with multiple processes as (e.g. on 2 nodes, 64 threads for each):
```
srun -n 2 python xirun_folder.py --nthreads 64 ...
```
Privilege nthreads over MPI processes.
"""

import os
import argparse
import logging
from pathlib import Path
import numpy as np
import re
import Corrfunc

from astropy.table import Table, vstack
from matplotlib import pyplot as plt

from kcorr.k_corrections import selection
from pycorr import TwoPointCorrelationFunction, TwoPointEstimator, KMeansSubsampler, utils, setup_logging

from LSS.common_tools import calculate_density_realizations
from LSS.tabulated_cosmo import TabulatedDESI
import LSS.cosmodesi_io_tools as io
import sys


logger = logging.getLogger('xirun_folder')


def compute_angular_weights(nthreads=8, gpu=False, dtype='f8', tracer='ELG', tracer2=None, mpicomm=None, mpiroot=None,nreal=129, **kwargs):
    logger.info('Computing angular weights')
    autocorr = tracer2 is None
    catalog_kwargs = kwargs

    fibered_data_positions1, fibered_data_weights1, fibered_data_positions2, fibered_data_weights2 = None, None, None, None
    parent_data_positions1, parent_data_weights1, parent_data_positions2, parent_data_weights2 = None, None, None, None
    parent_randoms_positions1, parent_randoms_weights1, parent_randoms_positions2, parent_randoms_weights2 = None, None, None, None

    if mpicomm is None or mpicomm.rank == mpiroot:

        fibered_data = io.read_full_positions_weights(name='data', fibered=True, tracer=tracer, **catalog_kwargs)
        parent_data, parent_randoms = io.read_full_positions_weights(name=['data', 'randoms'], fibered=False, tracer=tracer, **catalog_kwargs)
        fibered_data_positions1, fibered_data_weights1 = io.concatenate_data_randoms(fibered_data)
        (parent_data_positions1, parent_data_weights1), (parent_randoms_positions1, parent_randoms_weights1) = io.concatenate_data_randoms(parent_data, parent_randoms, **catalog_kwargs)
        if not autocorr:
            fibered_data = io.read_full_positions_weights(name='data', fibered=True, tracer=tracer2, **catalog_kwargs)
            parent_data, parent_randoms = io.read_full_positions_weights(name=['data', 'randoms'], fibered=False, tracer=tracer2, **catalog_kwargs)
            fibered_data_positions2, fibered_data_weights2 = io.concatenate_data_randoms(fibered_data)
            (parent_data_positions2, parent_data_weights2), (parent_randoms_positions2, parent_randoms_weights2) = io.concatenate_data_randoms(parent_data, parent_randoms, **catalog_kwargs)

    tedges = np.logspace(-4., 0.5, 41)
    # First D1D2_parent/D1D2_PIP angular weight
    wangD1D2 = TwoPointCorrelationFunction('theta', tedges, data_positions1=fibered_data_positions1, data_weights1=fibered_data_weights1,
                                            data_positions2=fibered_data_positions2, data_weights2=fibered_data_weights2,
                                            randoms_positions1=parent_data_positions1, randoms_weights1=parent_data_weights1,
                                            randoms_positions2=parent_data_positions2, randoms_weights2=parent_data_weights2,
                                            estimator='weight', engine='corrfunc', position_type='rdd', nthreads=nthreads, gpu=gpu,
                                            dtype=dtype, mpicomm=mpicomm, mpiroot=mpiroot,weight_attrs={'normalization': 'counter','nrealizations':nreal})

    # First D1R2_parent/D1R2_IIP angular weight
    # Input bitwise weights are automatically turned into IIP
    if autocorr:
         parent_randoms_positions2, parent_randoms_weights2 = parent_randoms_positions1, parent_randoms_weights1
    wangD1R2 = TwoPointCorrelationFunction('theta', tedges, data_positions1=fibered_data_positions1, data_weights1=fibered_data_weights1,
                                            data_positions2=parent_randoms_positions2, data_weights2=parent_randoms_weights2,
                                            randoms_positions1=parent_data_positions1, randoms_weights1=parent_data_weights1,
                                            randoms_positions2=parent_randoms_positions2, randoms_weights2=parent_randoms_weights2,
                                            estimator='weight', engine='corrfunc', position_type='rdd', nthreads=nthreads, gpu=gpu,
                                            dtype=dtype, mpicomm=mpicomm, mpiroot=mpiroot,weight_attrs={'normalization': 'counter','nrealizations':nreal})
    wangR1D2 = None
    if not autocorr:
        wangR1D2 = TwoPointCorrelationFunction('theta', tedges, data_positions1=parent_randoms_positions1, data_weights1=parent_randoms_weights1,
                                               data_positions2=fibered_data_positions2, data_weights2=fibered_data_weights2,
                                               randoms_positions1=parent_randoms_positions1, randoms_weights1=parent_randoms_weights1,
                                               randoms_positions2=parent_data_positions2, randoms_weights2=parent_data_weights2,
                                               estimator='weight', engine='corrfunc', position_type='rdd', nthreads=nthreads, gpu=gpu,
                                               dtype=dtype, mpicomm=mpicomm, mpiroot=mpiroot,weight_attrs={'normalization': 'counter','nrealizations':nreal})

    wang = {}
    wang['D1D2_twopoint_weights'] = wangD1D2
    wang['D1R2_twopoint_weights'] = wangD1R2
    wang['R1D2_twopoint_weights'] = wangR1D2

    return wang


def compute_correlation_function(corr_type, edges, distance, nthreads=8, gpu=False, dtype='f8', wang=None, split_randoms_above=30., weight_type='default', tracer='ELG', tracer2=None, recon_dir=None, rec_type=None, njack=120, nradjack=1, option=None, mpicomm=None, mpiroot=None, cat_read=None, dat_cat=None, ran_cat=None, rpcut=None, thetacut=None,nreal=129, **kwargs):

    wsum_data = None
    wsum_randoms = None
    autocorr = tracer2 is None
    catalog_kwargs = kwargs.copy()
    catalog_kwargs['weight_type'] = weight_type
    #catalog_kwargs['recon_dir'] = recon_dir
    with_shifted = rec_type is not None or recon_dir != "n"

    if 'angular' in weight_type and wang is None:
        wang = compute_angular_weights(nthreads=nthreads, gpu=gpu, dtype=dtype, weight_type=weight_type, tracer=tracer, tracer2=tracer2, mpicomm=mpicomm, mpiroot=mpiroot,nreal=nreal, **kwargs)
        logger.info('Done computing angular weights')

    data_positions1, data_weights1, data_samples1, data_positions2, data_weights2, data_samples2 = None, None, None, None, None, None
    randoms_positions1, randoms_weights1, randoms_samples1, randoms_positions2, randoms_weights2, randoms_samples2 = None, None, None, None, None, None
    shifted_positions1, shifted_weights1, shifted_samples1, shifted_positions2, shifted_weights2, shifted_samples2 = None, None, None, None, None, None
    jack_positions = None

    if mpicomm is None or mpicomm.rank == mpiroot:

        data, randoms = io.read_clustering_positions_weights(distance, name=['data', 'randoms'], recon_dir=recon_dir,rec_type=rec_type, tracer=tracer, option=option, cat_read=cat_read, dat_cat=dat_cat, ran_cat=ran_cat, **catalog_kwargs)

        if (with_shifted) & (cat_read == None):
            shifted = randoms  # above returned shifted randoms
            randoms = io.read_clustering_positions_weights(distance, name='randoms', rec_type=False, tracer=tracer, option=option, **catalog_kwargs)
        (data_positions1, data_weights1), (randoms_positions1, randoms_weights1) = io.concatenate_data_randoms(data, randoms, **catalog_kwargs)
        if with_shifted:
            shifted_positions1, shifted_weights1 = io.concatenate_data_randoms(data, shifted, **catalog_kwargs)[1]
        jack_positions = data_positions1

        # Guard: skip subsamples too small for pycorr. Crashes when there are 0 pairs in a bin maybe?
        # Annoyingly because we evaluate on NGC and SGC seperately, 10000 gals into 3 samples and then split into NGC/SGC often give less than this.
        if len(data_positions1[0]) < 1500: # BUG TODO. 900 works OK for 64 jackknifes. 
            return 

        if not autocorr:
            data, randoms = io.read_clustering_positions_weights(distance, name=['data', 'randoms'], recon_dir=recon_dir, rec_type=rec_type, tracer=tracer2, option=option, **catalog_kwargs)
            if with_shifted:
                shifted = randoms
                randoms = io.read_clustering_positions_weights(distance, name='randoms', rec_type=False, tracer=tracer2, option=option, **catalog_kwargs)
            (data_positions2, data_weights2), (randoms_positions2, randoms_weights2) = io.concatenate_data_randoms(data, randoms, **catalog_kwargs)
            if with_shifted:
                shifted_positions2, shifted_weights2 = io.concatenate_data_randoms(data, shifted, **catalog_kwargs)[1]
            jack_positions = [np.concatenate([p1, p2], axis=0) for p1, p2 in zip(jack_positions, data_positions2)]

    if njack >= 2:
        subsampler = KMeansSubsampler('angular', positions=jack_positions, nsamples=njack, nside=512, random_state=42, position_type='rdd',
                                      dtype=dtype, mpicomm=mpicomm, mpiroot=mpiroot)

        if mpicomm is None or mpicomm.rank == mpiroot:

            if nradjack > 1:
                # Define radial jack-knife bins to be approx. equal number in each bin, ignoring angular regions
                radial_edges = np.percentile(data_positions1[2], np.linspace(0, 100, nradjack + 1))
                # Ensure randoms and everything else is within the radial edges
                all_positions = [p[2] for p in randoms_positions1 if p is not None]
                all_positions.append(data_positions1[2])
                if shifted_positions1 is not None:
                    all_positions.append(shifted_positions1[2])
                if data_positions2 is not None:
                    all_positions.append(data_positions2[2])
                if randoms_positions2 is not None:
                    all_positions.extend([p[2] for p in randoms_positions2 if p is not None])
                if shifted_positions2 is not None:
                    all_positions.append(shifted_positions2[2])
                min_val = min([np.min(pos) for pos in all_positions])
                max_val = max([np.max(pos) for pos in all_positions])
                radial_edges[0] = min_val*0.99
                radial_edges[-1] = max_val*1.01
                logger.info(f'Using radial jack-knife edges: {radial_edges}')
                
            def get_label(positions):
                ang_labels = subsampler.label(positions)
                if nradjack < 2:
                    return ang_labels
                ra, dec, d = positions
                dlabels = np.digitize(d, radial_edges) - 1
                return ang_labels*nradjack + dlabels

            data_samples1 = get_label(data_positions1)
            randoms_samples1 = [get_label(p) for p in randoms_positions1]
            if with_shifted:
                shifted_samples1 = [get_label(p) for p in shifted_positions1]
            if not autocorr:
                data_samples2 = get_label(data_positions2)
                randoms_samples2 = [get_label(p) for p in randoms_positions2]
                if with_shifted:
                    shifted_samples2 = [get_label(p) for p in shifted_positions2]
    
            if args.ndens_cov:
                wsum_data, wsum_randoms = calculate_density_realizations(data_samples1, data_weights1, randoms_samples1, randoms_weights1, args.njack*args.nradjack)

    # These keyword arguments are where the 'angular' upweighting gets threaded through to corrfunc
    kwargs = {}
    kwargs.update(wang or {})
    selection_attrs = None
    if rpcut is not None: selection_attrs = {'rp': (rpcut, np.inf)}
    if thetacut is not None: selection_attrs = {'theta': (thetacut, np.inf)}
    randoms_kwargs = dict(randoms_positions1=randoms_positions1, randoms_weights1=randoms_weights1, randoms_samples1=randoms_samples1,
                          randoms_positions2=randoms_positions2, randoms_weights2=randoms_weights2, randoms_samples2=randoms_samples2,
                          shifted_positions1=shifted_positions1, shifted_weights1=shifted_weights1, shifted_samples1=shifted_samples1,
                          shifted_positions2=shifted_positions2, shifted_weights2=shifted_weights2, shifted_samples2=shifted_samples2)

    zedges = np.array(list(zip(edges[0][:-1], edges[0][1:])))
    mask = zedges[:,0] >= split_randoms_above
    zedges = [zedges[~mask], zedges[mask]]
    split_edges, split_randoms = [], []
    for ii, zedge in enumerate(zedges):
        if zedge.size:
            split_edges.append([np.append(zedge[:,0], zedge[-1,-1])] + list(edges[1:]))
            split_randoms.append(ii > 0)

    results = []
    if mpicomm is None:
        nran = len(randoms_positions1)
    else:
        nran = mpicomm.bcast(len(randoms_positions1) if mpicomm.rank == mpiroot else None, root=mpiroot)
    for i_split_randoms, edges in zip(split_randoms, split_edges):
        result = 0
        D1D2 = None
        for iran in range(nran if i_split_randoms else 1):
            tmp_randoms_kwargs = {}
            if i_split_randoms:
                # On scales above split_randoms_above, sum correlation function over multiple randoms
                for name, arrays in randoms_kwargs.items():
                    if arrays is None:
                        continue
                    else:
                        tmp_randoms_kwargs[name] = arrays[iran]
            else:
                # On scales below split_randoms_above, concatenate randoms
                for name, arrays in randoms_kwargs.items():
                    if arrays is None:
                        continue
                    elif isinstance(arrays[0], (tuple, list)):  # e.g., list of bitwise weights
                        array = [np.concatenate([arr[iarr] for arr in arrays], axis=0) for iarr in range(len(arrays[0]))]
                    else:
                        array = np.concatenate(arrays, axis=0)
                    tmp_randoms_kwargs[name] = array

            tmp = TwoPointCorrelationFunction(corr_type, edges, data_positions1=data_positions1, data_weights1=data_weights1, data_samples1=data_samples1,
                                              data_positions2=data_positions2, data_weights2=data_weights2, data_samples2=data_samples2,
                                              engine='corrfunc', position_type='rdd', nthreads=nthreads, gpu=gpu, dtype=dtype, **tmp_randoms_kwargs, **kwargs,
                                              D1D2=D1D2, mpicomm=mpicomm, mpiroot=mpiroot, selection_attrs=selection_attrs,weight_attrs={'normalization': 'counter','nrealizations':nreal}) 
            
            D1D2 = tmp.D1D2
            result += tmp
        results.append(result)
    return results[0].concatenate_x(*results), wang, wsum_data, wsum_randoms


def get_edges(corr_type='smu', bin_type='lin'):
    """
    Return bin-edge arrays for the requested 2-point correlation-function measurement.

    This helper centralizes the definition (or loading) of the bin edges used by
    :class:`pycorr.TwoPointCorrelationFunction` within this script.

    Parameters
    ----------
    corr_type : {{'smu', 'rppi', 'theta'}}, default='smu'
        The correlation-function parameterization
    bin_type : str, default='lin'
        Binning specification. Supported values depend on ``corr_type``:
        **Built-in presets**
            - ``'lin'``: use the script's default linear binning for the given ``corr_type``.
            - ``'log'``: use the script's default logarithmic binning (where applicable).
        **Custom binning from files**
            - Path to an ``.npz`` file:
                Load edges from a NumPy archive created with ``numpy.savez``.
                The archive must contain 1D edge arrays with names depending on ``corr_type``:

                - ``corr_type == 'rppi'``: arrays ``'rp'`` and ``'pi'``
                - ``corr_type == 'smu'`` : arrays ``'s'`` and ``'mu'``
                - ``corr_type == 'theta'``: array ``'theta'``
                This mode supports edge arrays of different lengths
            - Path to a text file readable by ``numpy.loadtxt``:
                If the file loads as a 1D array, it is interpreted as the edges for the
                primary axis (``s`` for ``smu``, ``rp`` for ``rppi``, or ``theta`` for ``theta``),
                with the secondary axis falling back to the default for that ``corr_type``.
                If the file loads as a 2D array, the first two rows are interpreted as
                the edges for the two axes (e.g. ``(rp_edges, pi_edges)`` for ``rppi``).
                The two rows must be the same length.


    Returns
    -------
    edges : tuple of ndarray
        Tuple of one or two 1D NumPy arrays containing bin edges:
        - for ``'smu'`` : ``(s_edges, mu_edges)``
        - for ``'rppi'``: ``(rp_edges, pi_edges)``
        - for ``'theta'``: ``(theta_edges,)``
        Edge arrays are monotonically increasing and define ``N-1`` bins for ``N`` edges.
    """


    if isinstance(bin_type, str) and bin_type.endswith('.npz'):
        dat = np.load(bin_type)
        if corr_type == 'rppi':
            return (dat['rp'], dat['pi'])
        elif corr_type == 'smu':
            return (dat['s'], dat['mu'])
        elif corr_type == 'theta':
            return (dat['theta'],)
        else:
            raise ValueError('corr_type must be one of ["smu", "rppi", "theta"]')

    if corr_type == 'smu':
        if bin_type == 'log':
            sedges = np.geomspace(0.01, 100., 49)
        elif bin_type == 'lin':
            sedges = np.linspace(0., 200, 201)
        else:
            read = np.loadtxt(bin_type)
            if read.ndim == 1:
                sedges = read
            elif read.ndim == 2:
                return (read[0], read[1])
            else:
                raise ValueError('if bin_type is a file path, the file must be text readable as a 1d or 2d array of values.')
        
        return (sedges, np.linspace(-1., 1., 201)) #s is input edges and mu evenly spaced between -1 and 1

    if corr_type == 'rppi':
        if bin_type == 'log':
            return (np.geomspace(0.01, 100., 49), np.linspace(-40., 40., 81))
        elif bin_type == 'lin':
            return (np.linspace(0., 200, 201), np.linspace(-40., 40, 101)) #transverse and radial separations are coded to be the same here
        else:
            read = np.loadtxt(bin_type)
            if read.ndim == 1:
                return (read, np.linspace(-40., 40., 81)) # just rp edges read
            elif read.ndim == 2:
                return (read[0], read[1]) # rp edges, pi edges
            else:
                raise ValueError('if bin_type is a file path, the file must be text readable as a 1d or 2d array of values.')
            
    if corr_type == 'theta':
        if bin_type == 'log' or bin_type == 'lin':
            return (np.linspace(0., 4., 101), )
        else:
            read = np.loadtxt(bin_type)
            if read.ndim == 1:
                return (read, )
            else:
                raise ValueError('if bin_type is a file path, the file must be text readable as a 1d array of values for theta.')

    raise ValueError('corr_type must be one of ["smu", "rppi", "theta"]')


def maybe_downsample_randoms(region, min_ratio=200., min_data=1500, **catalog_kwargs):
    """
    Uniformly downsample the saved randoms files of one region so that N_randoms / N_data (unweighted row counts,
    summed over the random files) is min_ratio, never lower. If a downsample is needed, the random files are
    overwritten on disk with the reduced version. Nothing is done if the ratio is already <= min_ratio.
    Should be called on a single process only.
    """
    import zlib
    import fitsio

    data_fn = io.catalog_fn(ctype='clustering', name='data', region=region, **catalog_kwargs)
    ran_fns = io.catalog_fn(ctype='clustering', name='randoms', region=region, **catalog_kwargs)
    if not ran_fns or not os.path.isfile(data_fn):
        return
    if not all(fn.endswith('.fits') for fn in ran_fns):
        logger.warning('Random downsampling only supports .fits files; skipping region {}.'.format(region))
        return

    with fitsio.FITS(data_fn) as fits:
        ndata = fits[1].get_nrows()
    if ndata < min_data:
        return # will be skipped as too small anyway
    nrans = []
    for fn in ran_fns:
        with fitsio.FITS(fn) as fits:
            if len(fits) != 2:
                logger.warning('{} has extra HDUs; skipping random downsampling.'.format(fn))
                return
            nrans.append(fits[1].get_nrows())
    ntot = sum(nrans)
    ntarget = int(np.ceil(min_ratio * ndata))
    if ntot <= ntarget:
        logger.info('Region {}: randoms/data = {:.1f} <= {:.0f}; no downsampling.'.format(region, ntot / ndata, min_ratio))
        return
    frac = ntarget / ntot

    for fn, nran in zip(ran_fns, nrans):
        nkeep = min(nran, int(np.ceil(frac * nran)))
        rng = np.random.default_rng()
        idx = np.sort(rng.choice(nran, size=nkeep, replace=False))
        table, header = fitsio.read(fn, ext=1, header=True)
        header.add_record({'name': 'RANSUB', 'value': True, 'comment': 'uniformly downsampled randoms'})
        header.add_record({'name': 'NRANORIG', 'value': int(nran), 'comment': 'rows before downsampling'})
        tmp_fn = '{}.tmp{}'.format(fn, os.getpid())
        try:
            fitsio.write(tmp_fn, table[idx], header=header, clobber=True)
            os.replace(tmp_fn, fn)
        finally:
            if os.path.exists(tmp_fn):
                os.remove(tmp_fn)
        logger.info('Region {}: downsampled {} from {} to {} rows (data rows {}; randoms/data {:.1f} -> {:.1f}).'.format(
            region, os.path.basename(fn), nran, nkeep, ndata, nran / ndata, nkeep / ndata))


def corr_fn(file_type='npy', region='', tracer='ELG', tracer2=None, recon_dir='n',rec_type=False, weight_type='default', bin_type='lin', njack=0, nradjack=0, nrandoms=8, split_randoms_above=10, out_dir='.', wang=None, rpcut=None, thetacut=None):
    if tracer2: tracer += '_' + tracer2
    if rec_type: tracer += '_' + rec_type
    if region: tracer += '_' + region
    #if recon_dir != 'n':
    #    out_dir += recon_dir+'/'
    split = '_split{:.0f}'.format(split_randoms_above) if split_randoms_above < np.inf else ''
    wang = '{}_'.format(wang) if wang is not None else ''
    radjack = 'x{:d}'.format(nradjack) if nradjack > 1 else ''
    root = '{}{}_{}_{}_njack{:d}{}_nran{:d}{}'.format(wang, tracer, weight_type, bin_type, njack, radjack, nrandoms, split)
    if rpcut is not None:
        root += '_rpcut{}'.format(rpcut)
    if thetacut is not None:
        root += '_thetacut{}'.format(thetacut)
    if file_type == 'npy':
        return os.path.join(out_dir, 'allcounts_{}.npy'.format(root))
    if file_type == 'ndens':
        return os.path.join(out_dir, 'ndens_{}.npy'.format(root))
    return os.path.join(out_dir, '{}_{}.txt'.format(file_type, root))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--select', help='subsamples to select, they must contain the specified string', type=str, default=None)
    parser.add_argument('--tracer', help='tracer(s) to be selected - 2 for cross-correlation', type=str, nargs='+', default=['LRG'])
    # Set basedir to the actual location of catalogs when starting with full (not clustering) catalogs for mocks. No need to set survey, verspec, version then.
    parser.add_argument('--basedir', help='where to find catalogs', type=str, default='/dvs_ro/cfs/cdirs/desi/survey/catalogs/')
    parser.add_argument('--survey', help='e.g., SV3, DA02, etc.', type=str, default='Y1')
    parser.add_argument('--verspec', help='version for redshifts', type=str, default='iron')
    parser.add_argument('--version', help='catalog version', type=str, default='test')
    parser.add_argument('--region', help='regions; by default, run on N, S; pass NS to run on concatenated N + S', type=str, nargs='*', choices=['N', 'S', 'NS','NGC','SGC','NGCS','DES','SGCnotDES','ALL'], default=None)
    parser.add_argument('--corr_type', help='correlation type', type=str, nargs='*', choices=['smu', 'rppi', 'theta'], default=['smu'])
    parser.add_argument('--weight_type', help='types of weights to use; use "default_angular_bitwise" for PIP with angular upweighting; "default" just uses WEIGHT column', type=str, default='default')
    parser.add_argument('--bin_type', help='binning type: log, lin, or a custom filepath defining the edges (see get_edges)', type=str, default='lin')
    parser.add_argument('--nran', help='number of random files to combine together (1-18 available)', type=int, default=4)
    parser.add_argument('--split_ran_above', help='separation scale above which RR are summed over each random file;\
                                                   typically, most efficient for xi < 1, i.e. sep > 10 Mpc/h;\
                                                   see https://arxiv.org/pdf/1905.01133.pdf', type=float, default=20)
    parser.add_argument('--njack', help='number of angular jack-knife subsamples; < 2 for no jack-knife error estimates', type=int, default=0)
    parser.add_argument('--nradjack', help='number of radial jack-knife subsamples; total jack-knives are njack*nradjack', type=int, default=1)
    parser.add_argument('--ndens_cov', help='whether to add in a number density column to the covariance matrix (use with njack)', default='n')
    parser.add_argument('--gpu', help='whether to run on the GPU', action='store_true')
    parser.add_argument('--nthreads', help='number of threads (defaults to 4 if --gpu else 128)', type=int, default=None)
    parser.add_argument('--outdir', help='base directory for output (default: SCRATCH)', type=str, default=None)
    #parser.add_argument('--mpi', help='whether to use MPI', action='store_true', default=False)
    # arguments relevant for when running directly from full catalogs.
    #only relevant for reconstruction
    parser.add_argument('--rec_type', help='reconstruction algorithm + reconstruction convention, but only if included in the catalog filename between dots, otherwise leave blank', choices=['IFTPrecsym', 'IFTPreciso','IFTrecsym', 'IFTreciso', 'MGrecsym', 'MGreciso'], type=str, default=None)
    parser.add_argument('--recon_dir', help='if recon catalogs are in a subdirectory, put that here', type=str, default='n')
    parser.add_argument('--cosmo', help='e.g., AbacusSummit cosmology', type=int, default=0)
    parser.add_argument('--overwrite', help='whether to overwrite existing files or skip calculations if already performed', type=str, default='y', choices=['y', 'n'])
    parser.add_argument('--rpcut', help='apply the rp-cut', type=float, default=None)
    parser.add_argument('--thetacut', help='apply the theta-cut (more up-to-date fibre collision correction), standard: 0.05', type=float, default=None)
    parser.add_argument('--nreal', help='number of realizations for bitweights', type=int, default=129)
    parser.add_argument('--downsample_randoms', help='uniformly downsample the random files so that N_ran/N_data (unweighted, per region) equals --min_ran_ratio; OVERWRITES the random files on disk', type=str, default='n', choices=['y', 'n'])
    parser.add_argument('--min_ran_ratio', help='ratio of random to data rows never to be gone below when downsampling randoms', type=float, default=200.)
    setup_logging()
    args = parser.parse_args()


    logger.info(f"Corrfunc file location: {Corrfunc.__file__}")
    logger.info(f"Python executable: {sys.executable}")

    gpu, nthreads = args.gpu, args.nthreads
    if nthreads is None:
        if gpu: nthreads = 4
        else: nthreads = 128
    

    if args.ndens_cov == 'y' and args.njack > 1:
        args.ndens_cov = True
    elif args.ndens_cov == 'n':
        args.ndens_cov = False
    else:
        raise ValueError('ndens_cov must be y or n')

    mpicomm, mpiroot = None, None
    if True:#args.mpi:
        from pycorr import mpi
        mpicomm = mpi.COMM_WORLD
        mpiroot = 0

    
    if os.path.normpath(args.basedir) == os.path.normpath('/dvs_ro/cfs/cdirs/desi/survey/catalogs/'):
        cat_dir = io.catalog_dir(base_dir=args.basedir, survey=args.survey, verspec=args.verspec, version=args.version)
    elif os.path.normpath(args.basedir) == os.path.normpath('/global/project/projectdirs/desi/users/acarnero/mtl_mock000_univ1/'):
        cat_dir = args.basedir
        args.region = ['']
    else:
        cat_dir = args.basedir
    if mpicomm is None or mpicomm.rank == mpiroot:
        logger.info('Catalog directory is {}.'.format(cat_dir))

    if args.outdir is None:
        out_dir = os.path.join(io.get_scratch_dir(), args.survey,args.version)
    else:
        out_dir = args.outdir
    if mpicomm is None or mpicomm.rank == mpiroot:
        logger.info('Output directory is {}.'.format(out_dir))

    tracer, tracer2 = args.tracer[0], None
    if len(args.tracer) > 1:
        tracer2 = args.tracer[1]
        if len(args.tracer) > 2:
            raise ValueError('Provide <= 2 tracers!')
    if tracer2 == tracer:
        tracer2 = None # otherwise counting of self-pairs
        
    if args.cosmo == 0:
        distance = TabulatedDESI().comoving_radial_distance
    else:
        from cosmoprimo.fiducial import AbacusSummit
        cosmo = AbacusSummit(args.cosmo)
        distance = cosmo.comoving_radial_distance

    regions = args.region
    if regions is None:
        regions = io.get_regions(args.survey, rec=bool(args.rec_type))

    if args.bin_type != 'log' and args.bin_type != 'lin' and not os.path.exists(args.bin_type):
        raise ValueError('bin_type must be one of ["log", "lin"] or a path to a file with edges.')
    bintype_str = args.bin_type

    if os.path.exists(args.bin_type):
        bintype_str = 'custom'

    logger.info('Checking for clustering catalogs in {} for tracer {}.'.format(cat_dir, tracer))

    # Now search the cat_dir for catalogs and process all of them 
    # names like BGS_BRIGHT_CEN_mag-22.6473to-21.9413_gr0.9778to1.0755_NGC_clustering.dat.fits
    # names like {TRACER}_{SUBSAMPLE}_{REG}_clustering.dat.fits
    # randoms like BGS_BRIGHT_CEN_mag-20.7092to-20.3206_gr0.7922to0.9222_NGC_0_clustering.ran.fits
    # randoms like {TRACER}_{SUBSAMPLE}_{REG}_{NUM}_clustering.ran.fits
    folder_path = Path(cat_dir)
    files = [f for f in folder_path.iterdir() if f.suffix == ".fits"]

    processed = []

    for f in files:
        not_enough_data = False

        fmt = f"{tracer}_(?P<subsample>.+)_(?P<region>NGC)_clustering.dat.fits" # Only match the NGC one to avoid duplication of the subsample
        match = re.match(fmt, f.name)
        if not match:
            continue
        subsample = match.group('subsample')
        tracer_full = f"{tracer}_{subsample}"
        if tracer_full in processed:
            continue
        processed.append(tracer_full)

        if args.select is not None and args.select == '2p': # for mag and SFvsQ only samples
            if 'SHAPE_R' in subsample or 'LOGMSTAR' in subsample or 'LOGMSTAR' in subsample or 'LOGSSFR' in subsample or 'HALPHA_EW' in subsample or 'DN4000' in subsample or 'G_R_BEST' in subsample or 'ABS_MAG_R' in subsample or 'c9050' in subsample:
                #logger.info(f"Skipping tracer {tracer_full} as it does not match the selection criteria.")
                continue
        elif args.select is not None and args.select not in subsample:
            #logger.info(f"Skipping tracer {tracer_full} as it does not match the selection criteria.")
            continue

        logger.info(f"Processing tracer {tracer_full}.")

        catalog_kwargs = dict(tracer=tracer_full, tracer2=tracer2, survey=args.survey, cat_dir=cat_dir, recon_dir=args.recon_dir,rec_type=args.rec_type) # survey required for zdone
        base_file_kwargs = dict(tracer=tracer_full, tracer2=tracer2, recon_dir=args.recon_dir,rec_type=args.rec_type, weight_type=args.weight_type, bin_type=bintype_str, njack=args.njack, nradjack=args.nradjack, nrandoms=args.nran, split_randoms_above=args.split_ran_above, rpcut=args.rpcut, thetacut=args.thetacut)
        
        for region in regions:

            if args.downsample_randoms == 'y':
                if mpicomm is None or mpicomm.rank == mpiroot:
                    maybe_downsample_randoms(region, min_ratio=args.min_ran_ratio, nrandoms=args.nran, **catalog_kwargs)
                if mpicomm is not None:
                    mpicomm.Barrier() # wait for downsampling to finish on head node before continuing

            wang = None
            for corr_type in args.corr_type:
                fn = corr_fn(file_type='npy', region=region, out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)
                fn_ndens = corr_fn(file_type='ndens', region=region, out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)

                # If it already exists, skip it
                if mpicomm is None or mpicomm.rank == mpiroot:
                    if os.path.exists(fn) and args.overwrite == 'n':
                        if not args.ndens_cov or os.path.exists(fn_ndens):
                            logger.info('SKIPPING correlation function {} in region {} as the results file already exists.'.format(corr_type, region))
                            continue

                logger.info('Computing correlation function {} in region {}.'.format(corr_type, region))
                edges = get_edges(corr_type=corr_type, bin_type=args.bin_type)
            
                returned = compute_correlation_function(corr_type, edges=edges, distance=distance, nrandoms=args.nran, split_randoms_above=args.split_ran_above, nthreads=nthreads, gpu=gpu, region=region, weight_type=args.weight_type, njack=args.njack, nradjack=args.nradjack, wang=wang, mpicomm=mpicomm, mpiroot=mpiroot, rpcut=args.rpcut, thetacut=args.thetacut,nreal=args.nreal, **catalog_kwargs)

                # Save pair counts
                if mpicomm is None or mpicomm.rank == mpiroot:
                    if returned is not None:
                        result, wang, wsum_data, wsum_randoms = returned
                        # Save correlation function
                        result.save(fn)
                        # Save density realizations
                        if wsum_data is not None and wsum_randoms is not None:
                            np.save(fn_ndens, (wsum_data, wsum_randoms))
                    else:
                        not_enough_data = True

            # Save angular upweighting results if computed
            if mpicomm is None or mpicomm.rank == mpiroot: # TODO overwrite check here too? or earlier so we don't compute?
                if wang is not None:
                    for name in wang:
                        if wang[name] is not None:
                            wang[name].save(corr_fn(file_type='npy', region=region, out_dir=os.path.join(out_dir, 'wang'), **base_file_kwargs, wang=name))

        
        if not not_enough_data:

            # Save combination and .txt files
            for corr_type in args.corr_type:
                all_regions = regions.copy()
                if mpicomm is None or mpicomm.rank == mpiroot:
                    if 'N' in regions and 'S' in regions:  # let's combine
                        # check if summed already exists
                        fn_nscomb = corr_fn(file_type='npy', region='NScomb', out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)
                        if not os.path.exists(fn_nscomb) or args.overwrite == 'y':
                            result = sum([TwoPointCorrelationFunction.load(
                                        corr_fn(file_type='npy', region=region, out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)).normalize() for region in ['N', 'S']])
                            result.save(fn_nscomb)
                        all_regions.append('NScomb')
                    if 'NGC' in regions and 'SGC' in regions:  # let's combine
                        fn_gccomb = corr_fn(file_type='npy', region='GCcomb', out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)
                        if not os.path.exists(fn_gccomb) or args.overwrite == 'y':
                            result = sum([TwoPointCorrelationFunction.load(corr_fn(file_type='npy', region=region, out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)).normalize() for region in ['NGC', 'SGC']])
                            result.save(fn_gccomb)
                        all_regions.append('GCcomb')
                        if args.ndens_cov:
                            fn_ndens_gccomb = corr_fn(file_type='ndens', region='GCcomb', out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)
                            if not os.path.exists(fn_ndens_gccomb) or args.overwrite == 'y':
                                (wsum_data, wsum_randoms) = sum([np.load(corr_fn(file_type='ndens', region=region, out_dir=os.path.join(out_dir, corr_type), **base_file_kwargs)) for region in ['NGC', 'SGC']])
                                np.save(fn_ndens_gccomb, (wsum_data, wsum_randoms))



    logger.info(f"Finished computing correlation functions for tracer {tracer} and subsample {subsample}.")
