"""Run the examples of the user guide (docs/guide/*.rst).

All the python blocks of a page are run in the same namespace, in their
order. The blocks with the option ``:class: needs-data`` are skipped:
they need an internet connection or real data.
"""
import glob
import os
import re

import pytest

import simcube

GUIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     '..', 'docs', 'guide')
PAGES = sorted(glob.glob(os.path.join(GUIDE, '*.rst')))


def get_blocks(path):
    """Return the python blocks of a page.

    :param path: Path to a rst file.

    :return: A list of tuples (number of the first line, code).
    """
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')
    blocks = list()
    i = 0
    while i < len(lines):
        if lines[i].strip() != '.. code-block:: python':
            i += 1
            continue
        i += 1
        skipped = False
        while lines[i].strip().startswith(':'):
            skipped = skipped or 'needs-data' in lines[i]
            i += 1
        start = i
        # the block ends at the first line which is not indented
        while i < len(lines) and (
                not lines[i].strip() or re.match(r'   \s*\S', lines[i])):
            i += 1
        if not skipped:
            blocks.append(
                (start + 1, '\n'.join(line[3:] for line in lines[start:i])))
    return blocks


@pytest.mark.parametrize('path', PAGES, ids=[
    os.path.splitext(os.path.basename(path))[0] for path in PAGES])
def test_guide(path, in_tmpdir):
    if os.path.basename(path) == 'cubes.rst':
        simcube.make_spectral_cube('cube.hdf5')
    namespace = {'__name__': 'guide'}
    for line, code in get_blocks(path):
        # empty lines are added to get the right line number in the errors
        exec(compile('\n' * (line - 1) + code, path, 'exec'), namespace)
