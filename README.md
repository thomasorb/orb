![header](docs/images/svg/orb_header.jpg?raw=true "Title")

# ORB

[ORB](https://github.com/thomasorb/orb) is the kernel module for the
whole suite of data reduction and analysis tools for
[SITELLE](http://www.cfht.hawaii.edu/Instruments/Sitelle):
[ORBS](https://github.com/thomasorb/orbs) (data reduction) and
[ORCS](https://github.com/thomasorb/orcs) (analysis of the spectral cubes).

It provides basic access to the data cubes as well as the fitting
engine of ORCS and numerous utility functions for the analysis of
interferometric and spectral data, imaging data, astrometry,
photometry. It also contains simulation tools, for SITELLE, SpIOMM and THÉSÉE.

A first example, which simulates an interferogram and fits its spectrum:

```python
import orb.sim

sim = orb.sim.Interferogram(842, 'SN3')
sim.add_line('Halpha', vel=50, flux=1000)
sim.add_line('[NII]6584', vel=50, flux=300)
spectrum = sim.get_interferogram().get_spectrum()

fit = spectrum.fit(['Halpha', '[NII]6584'], pos_def=['1', '1'], pos_cov=[40.])
print(fit)
```


## Documentation

You can find the up-to-date documentation here:

https://orb.readthedocs.io/en/latest/

It contains a user guide and the documentation of the code. To build it from the sources:

```bash
pip install -r docs/requirements-docs.txt
sphinx-build docs docs/_build/html
```


## installation instructions with Anaconda (should work on Linux and Mac OSX, Windows is not supported anymore)

### 1. download Miniconda for your OS and python 3.10.

**If you already have [Anaconda](https://www.anaconda.com/) installed go to step 2**

instructions are here: [Miniconda — Conda](https://conda.io/miniconda.html)
1. place the downloaded file on your home directory
2. install it (use the real file name instead of `Miniconda*.sh`)
```bash
bash Miniconda*.sh
```
You may have to run
```bash
conda init bash
```

### 2. install `conda-build` tools
```bash
conda install conda-build
```
### 3. create environment from a conda environment file.

Copy the [orb3.yml](docs/orb3.yml) file anywhere on your system then run:

```bash
conda env create -f orb3.yml
```

**note:** If you want to change the name of the created environment you can modify the first line of the file ```name: orb3```.

### 4. add ORB module

clone [ORB](https://github.com/thomasorb/orb)
```bash
cd
mkdir orb-stable # this is an example and the folder can be the one you wish (but the following lines must be changed accordingly)
cd orb-stable
git clone https://github.com/thomasorb/orb.git
conda activate orb3 # you don't need to do it if you are already in the orb3 environment
cd orb
pip install numba # only if the environment was created before ORB used numba
python setup.py install # not for developer
```
**(developer only)**
```bash
cd
echo '/absolute/path/to/orb-stable/orb' > ~/miniconda3/envs/orb3/lib/python3.10/site-packages/conda.pth
```

Test it:
```bash
conda activate orb3 # you don't need to do it if you are already in the orb3 environment
python -c 'import orb.core'
```

### 5. Run jupyter

```bash
conda activate orb3 # you don't need to do it if you are already in the orb3 environment
jupyter lab
```
You should now have your web browser opened and showing the jupyter lab interface !


### Compiled functions

The functions which must be fast are compiled by [Numba](https://numba.pydata.org/) the first time they are called, which may take a few tens of seconds. The result is kept on disk, so that the next sessions start directly. There is nothing to build when ORB is installed or updated: the former Cython modules (`cutils`, `cgvar`) do not exist anymore. If ORB is used directly from its folder, the old compiled files can be removed (`rm orb/*.so orb/*.c`).

## Troubleshooting

### Create an environment manually

If the environment cannot be built from the [orb3.yml](docs/orb3.yml) file, you can create an environment and install the needed modules manually.

```bash
conda create -n orb3  -c conda-forge -c astropy -c anaconda python=3.10.9 numpy=1.24.2 scipy=1.10.1 matplotlib astropy=5.2.1 numba h5py dill pandas=1.5.3 pytables=3.7.0 jupyterlab photutils=1.5.0 astroquery reproject gitpython pyregion=2.1.1

conda activate orb3

pip install gvar==11.11.1 --no-deps
pip install lsqfit==13.0 --no-deps
pip install fpdf --no-deps
```

### Use recent versions of the libraries

ORB, ORBS and ORCS also run with recent versions of the libraries (Python 3.13, numpy 2.5, scipy 1.18, astropy 8.0, pandas 3.1, numba 0.68, gvar 13.1, lsqfit 13.3). The exact versions with which the test suites pass are listed in [docs/requirements-recent.txt](docs/requirements-recent.txt):

```bash
conda create -n orb-recent python=3.13
conda activate orb-recent
pip install -r docs/requirements-recent.txt
```

then install ORB as described above.

### Building GVAR
If you encounter a problem building gvar you may want to install build-essential (for Ubuntu users)
```
sudo apt install build-essential
```

### Check the version of the packages

- [Here](docs/orb3-ver.txt) is a list of all the versions of the packages on a working installation ([docs/orb3-ver.txt](docs/orb3-ver.txt)). Higher versions generally work but not in some cases.

- These packages are known to raise exceptions when using the latest version. After uninstalling them you can install them again in a working version using the following:
```bash
conda install astropy=4.2.1
conda install photutils=1.0.1
```
### Save your environment file

The orb3.yml environment file was created with the following command in a working environment

```bash
conda env export -n orb3 > orb3.yml
```

	  

## Tests and benchmarks

The folder `tests` contains a test suite which checks the numerical results of ORB against reference values (stored in `tests/reference`) and runs the examples of the user guide. It also contains a benchmark of the core functions:

```bash
pip install pytest
pytest tests                      # check against the reference values
pytest tests --update-reference   # rewrite the reference values (after a wanted change of the results)
python tests/benchmark.py --output bench.json
python tests/benchmark.py --compare tests/reference/benchmark_master.json bench.json
```

The reference values fix the behaviour of the code at the time they were written: they detect any change of the results, they are not a proof that the results are correct.
