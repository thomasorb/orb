from setuptools import setup, find_namespace_packages
import io
import codecs
import os
import sys

packages = find_namespace_packages(where=".")

here = os.path.abspath(os.path.dirname(__file__))

with io.open(os.path.join(here, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='orb-kernel',
    version='3.0',
    url='https://github.com/thomasorb/orb',
    license='GPLv3+',
    author='Thomas Martin',
    author_email='thomas.martin.1@ulaval.ca',
    maintainer='Thomas Martin',
    maintainer_email='thomas.martin.1@ulaval.ca',
    description='Kernel module for the reduction and analysis of SITELLE data',
    long_description=long_description,
    packages=packages,
    package_dir={"": "."},
    include_package_data=True,
    package_data={
        '':['LICENSE.txt', '*.rst', '*.txt', 'docs/*', 'README.md'],
        'orb':['data/*']},
    exclude_package_data={
        '': ['*~', '*.pyc', '*.nbi', '*.nbc']},
    platforms='any',
    scripts=[
        'scripts/orb-convert',],
    classifiers = [
        'Programming Language :: Python',
        'Development Status :: 4 - Beta',
        'Natural Language :: English',
        'License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)',
        'Operating System :: OS Independent' ],
)
