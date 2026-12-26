"""Small timing helper shared by the benchmarks of ORB, ORBS and ORCS.

A benchmark script registers some functions with Bench.run(), each
function is called several times and the best (minimum) time is
kept: it is the less sensitive to the load of the machine. Results
are written in a JSON file together with the versions of the main
libraries, so that two runs (e.g. before and after an optimization,
or with two sets of libraries) can be compared with::

    python tests/benchmark.py --output new.json
    python tests/benchmark.py --compare tests/reference/benchmark_master.json new.json

The same file is copied verbatim in the ``tests`` folder of the three
packages.
"""
import argparse
import json
import os
import platform
import sys
import time


def environment_info():
    """Return the versions of python and of the main libraries."""
    info = {'python': platform.python_version(),
            'machine': platform.machine(),
            'cpu_count': os.cpu_count()}
    for name in ('numpy', 'scipy', 'astropy', 'gvar', 'lsqfit', 'pandas',
                 'h5py', 'numba', 'Cython'):
        try:
            info[name] = __import__(name).__version__
        except Exception:
            info[name] = None
    return info


class Bench(object):
    """Run and time a set of functions."""

    def __init__(self, select=None, verbose=True):
        """
        :param select: (Optional) Only the benchmarks which name
          contains this string are run.

        :param verbose: (Optional) If True, print each result.
        """
        self.select = select
        self.verbose = verbose
        self.results = dict()

    def run(self, name, func, repeat=5, items=1, unit='call'):
        """Time func().

        :param name: Name of the benchmark.

        :param func: Function called without any argument.

        :param repeat: Number of calls. The best time is kept.

        :param items: Number of elements (e.g. fitted spectra)
          processed during one call. The time per element is also
          reported.

        :param unit: Name of an element.

        :return: The value returned by the last call of func.
        """
        if self.select is not None and self.select not in name:
            return None
        times = list()
        out = None
        for _ in range(repeat):
            start = time.perf_counter()
            out = func()
            times.append(time.perf_counter() - start)
        best = min(times)
        self.results[name] = {
            'best': best, 'median': sorted(times)[len(times) // 2],
            'repeat': repeat, 'items': items, 'unit': unit,
            'per_item': best / float(items)}
        if self.verbose:
            print('{:<45s} {:>10.4f} s   {:>10.3f} ms/{}'.format(
                name, best, 1e3 * best / float(items), unit), flush=True)
        return out

    def save(self, path, extra=None):
        """Write the results in a JSON file."""
        out = {'environment': environment_info(), 'results': self.results}
        if extra is not None:
            out.update(extra)
        with open(path, 'w') as f:
            json.dump(out, f, indent=1, sort_keys=True)


def compare(path_a, path_b):
    """Print the comparison of two result files (b with respect to a)."""
    with open(path_a) as f:
        a = json.load(f)
    with open(path_b) as f:
        b = json.load(f)
    print('{:<45s} {:>12s} {:>12s} {:>9s}'.format(
        'benchmark', 'a (ms)', 'b (ms)', 'speedup'))
    for name in sorted(a['results']):
        if name not in b['results']:
            continue
        ta = a['results'][name]['per_item']
        tb = b['results'][name]['per_item']
        print('{:<45s} {:>12.3f} {:>12.3f} {:>8.2f}x'.format(
            name, 1e3 * ta, 1e3 * tb, ta / tb))
    for key in sorted(a['environment']):
        va, vb = a['environment'].get(key), b['environment'].get(key)
        if va != vb:
            print('# {}: {} -> {}'.format(key, va, vb))


def main(run_all, description):
    """Command line interface of a benchmark script.

    :param run_all: function run_all(bench) which runs all the
      benchmarks with the given Bench instance.

    :param description: Description of the script.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--output', default=None,
                        help='path to the output JSON file')
    parser.add_argument('--select', default=None,
                        help='run only the benchmarks containing this string')
    parser.add_argument('--compare', nargs=2, metavar=('A', 'B'), default=None,
                        help='compare two result files and exit')
    args = parser.parse_args()
    if args.compare is not None:
        compare(*args.compare)
        return
    bench = Bench(select=args.select)
    run_all(bench)
    if args.output is not None:
        bench.save(args.output)
        print('results written in', args.output)
