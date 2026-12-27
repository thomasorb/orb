#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: parallel.py

"""Parallel processing based on persistent worker processes."""

## Copyright (c) 2010-2020 Thomas Martin <thomas.martin.1@ulaval.ca>
## 
## This file is part of ORB
##
## ORB is free software: you can redistribute it and/or modify it
## under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## ORB is distributed in the hope that it will be useful, but WITHOUT
## ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
## or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
## License for more details.
##
## You should have received a copy of the GNU General Public License
## along with ORB.  If not, see <http://www.gnu.org/licenses/>.

import logging
import os
import getpass
import multiprocessing
import dill
import multiprocessing.forkserver
import traceback

import numpy as np

# see https://stackoverflow.com/questions/8804830/python-multiprocessing-picklingerror-cant-pickle-type-function
def run_dill_encoded(payload):
    """Run a function serialized with dill (executed by the worker).

    :param payload: Tuple (function, arguments) serialized with dill.

    :return: The result of the function. If an exception is raised, the
      traceback is printed and None is returned.
    """
    fun, args = dill.loads(payload)
    try:
        return fun(*args)
    except Exception:
        print('%s: %s' % (fun, traceback.format_exc()))

def apply_async(pool, fun, args):
    """Submit a function to a pool. The function is serialized with dill, which
    accepts more objects than pickle (e.g. lambda and local functions).

    :param pool: multiprocessing.Pool instance.

    :param fun: Function to run.

    :param args: Tuple of the arguments of the function.

    :return: A multiprocessing.pool.AsyncResult instance.
    """
    payload = dill.dumps((fun, args))
    return pool.apply_async(run_dill_encoded, (payload,))

# Imported once by the fork server: the workers are created with the
# modules already loaded instead of importing everything again.
PRELOADED_MODULES = ('orb.core', 'orb.fft', 'orb.fit', 'orb.utils.fitmodel',
                     'orb.utils.image', 'orb.utils.astrometry')

# Maximum number of threads used by the linear algebra libraries in each
# worker. There is already one worker by cpu.
THREADS_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                     'MKL_NUM_THREADS')

# Number of jobs run by a worker before it is replaced by a new one, which
# frees its memory (e.g. gvar keeps the covariances of all the variables
# created by a process).
MAX_JOBS_PER_WORKER = 20


def _init_worker():
    """Run once by each worker when it is created"""
    # forked workers would otherwise share the same random state
    np.random.seed()


def _get_context(spawn=False):
    """Return the multiprocessing context used to create the workers.

    :param spawn: (Optional) If True, each worker is a new python
      process. If False, workers are forked from a clean server process
      in which ORB is already loaded (default False).
    """
    if spawn or 'forkserver' not in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context('spawn')

    context = multiprocessing.get_context('forkserver')
    context.set_forkserver_preload(['__main__'] + list(PRELOADED_MODULES))

    # the server is started once and gives its environment to all the
    # workers. Values set by the user are kept.
    unset = [key for key in THREADS_VARIABLES if key not in os.environ]
    try:
        for key in unset:
            os.environ[key] = '1'
        multiprocessing.forkserver.ensure_running()
    finally:
        for key in unset:
            del os.environ[key]
    return context


class JobServer(object):
    """Pool of processes which run the submitted functions."""

    def __init__(self, ncpus, timeout=1000, spawn=False):
        """
        :param ncpus: Number of processes. 0 means all the available cpus.

        :param timeout: (Optional) Job timeout in s (default 1000).

        :param spawn: (Optional) If True, each worker is started as a new
          python process, which is much slower (default False).
        """
        self.ncpus = int(ncpus)
        self.timeout = int(timeout)

        if self.ncpus == 0:
            self.ncpus = multiprocessing.cpu_count()

        self.pool = _get_context(spawn=spawn).Pool(
            processes=self.ncpus, initializer=_init_worker,
            maxtasksperchild=MAX_JOBS_PER_WORKER)

    def submit(self, func, args=(), modules=()):
        """Submit a job.

        :param func: Function to run.

        :param args: (Optional) Tuple of the arguments of the function.

        :param modules: (Optional) Not used (kept for compatibility):
          modules must be imported by the function.

        :return: a :py:class:`Job` instance. Call it to get the result.
        """
        if not isinstance(args, tuple):
            raise TypeError('args must be a tuple')

        if not isinstance(modules, tuple):
            raise TypeError('modules must be a tuple')

        job = apply_async(self.pool, func, args)

        return Job(job, self.timeout)

    def close(self, terminate=False):
        """Stop the workers. Can be called more than once.

        :param terminate: (Optional) If True, running jobs are killed. If
          False, wait for their end (default False).
        """
        if self.pool is None: return
        pool, self.pool = self.pool, None
        if terminate:
            pool.terminate()
        else:
            pool.close()
        pool.join()
        logging.debug('parallel processing closed')

    def __del__(self):
        """Stop the workers when the server is destroyed"""
        try:
            self.close()
        except Exception:
            # may happen when the interpreter is being closed
            pass


class Job(object):
    """Job submitted to a :py:class:`JobServer`. The result is obtained by
    calling the instance."""

    def __init__(self, job, timeout):
        """Init the job.

        :param job: multiprocessing.pool.AsyncResult instance.

        :param timeout: Timeout in s. It is stored but not used: there is no
          limit on the duration of a job.
        """
        self.job = job
        self.timeout = int(timeout)

    def __call__(self):
        """Wait for the end of the job.

        :return: The result of the function, or None if the job failed (the
          exception is logged).
        """
        try:
            return self.job.get()#timeout=self.timeout)
        except Exception:
            logging.info('exception occured during worker execution: {}'.format(
                traceback.format_exc()))


def get_ncpus(ncpus):
    """Return ncpus considering the target ncpus and the hard limits setting

    :param ncpus: Number of cpus asked for. 0 means all the available cpus.

    :return: The number of cpus to use. It differs from ncpus only if ncpus
      is 0, a limit is written in /etc/orb-kernels-ncpus and the user is not
      in the list /etc/orb-kernels-wl.
    """
    
    WL_PATH = '/etc/orb-kernels-wl' # user white list
    NCPUS_PATH = '/etc/orb-kernels-ncpus' # ncpus limit

    # check if a hard configuration exists
    max_cpus = None
    if os.path.exists(NCPUS_PATH):
        with open(NCPUS_PATH, 'r') as f:
            for line in f:
                try:
                    max_cpus = int(line)
                except: pass

    in_wl = False
    if os.path.exists(WL_PATH):
        with open(WL_PATH, 'r') as f:
            for line in f:
                if getpass.getuser() in line:
                    in_wl = True
                    break

    if ncpus == 0 and not in_wl and max_cpus is not None:
        ncpus = max_cpus
        logging.debug('max cpus limited to {} because of machine hard limit configuration'.format(max_cpus))
    return ncpus


def init_pp_server(ncpus=0, silent=False, use_ray=False, timeout=1000):
    """Initialize a server for parallel processing.

    :param ncpus: (Optional) Number of cpus to use. 0 means use all
      available cpus (default 0)

    :param silent: (Optional) If silent no message is printed
      (Default False).

    :param use_ray: (Optional) Not used anymore (kept for compatibility).

    :param timeout: (Optional) Job timeout in s (default 1000).

    :return: a tuple (:py:class:`JobServer`, number of cpus)
    """
    if use_ray:
        logging.warning('use_ray is deprecated, its value is not used anymore')

    job_server = JobServer(get_ncpus(ncpus), timeout=timeout)
    ncpus = job_server.ncpus

    if not silent:
        logging.info("Init of the parallel processing server with %d threads"%ncpus)
    else:
        logging.debug("Init of the parallel processing server with %d threads"%ncpus)

    return job_server, ncpus


def close_pp_server(js, silent=False, terminate=False):
    """Close a parallel processing server.

    :param js: Job server returned by init_pp_server().

    :param silent: (Optional) If silent no message is printed
      (Default False).

    :param terminate: (Optional) If True, running jobs are killed. If
      False, wait for their end (default False).
    """
    if not silent:
        logging.info("Closing parallel processing server")
    else:
        logging.debug("Closing parallel processing server")
    js.close(terminate=terminate)


def get_stats_str(js):
    """Return job server informations as a string

    :param js: Job server returned by init_pp_server().

    :return: A string
    """
    return 'ncpus: {}, timeout: {}'.format(js.ncpus, js.timeout)


def timed_process(func, timeout, args=list()):
    """Run a timed process which terminates after timeout seconds if it
    does not return before.

    :param func: Timed func which will be terminated after timeout
      seconds. must be ``func(*args, returned_dict)``. The
      results of the function must be put in returned_dict.

    :param timeout: Timeout in s.

    :param args: arguments of the function

    :return: returned_dict

    .. note:: from https://stackoverflow.com/questions/492519/timeout-on-a-function-call

    """
    if not isinstance(args, list): raise TypeError('args must be a list')

    returned_dict = multiprocessing.Manager().dict()
    args.append(returned_dict)
    
    p = multiprocessing.Process(
        target=func,
        args=args)
    
    p.start()
    p.join(timeout)
    if p.is_alive():
        logging.debug("process reached timeout")

        # Terminate
        p.terminate()
        p.join()
        
    return returned_dict
