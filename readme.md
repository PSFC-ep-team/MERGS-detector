MERGS-detector
================

This is a collection of Python scripts for simulating detector behavior using Grasshopper/Geant4.
The main ones are as follows:
* `detector.py` will compute the sensitivity of a detector of a given material and dimensions to electrons, photons, and neutrons.
* `visualization.py` will make a heatmap of electrons entering a detector.
* `experiment.py` will run a bunch of simulations with 2.5 MeV electrons that are supposed to represent a real experimental setup.
* `pareto.py` will optimize a bunch of detectors for 16.7 MeV electrons and plot the pareto front of best detectors.
* `simulation.py` is not meant to be run on its own, but rather contains the underlying Python–Grasshopper interface.

## Usage

None of the scripts do anything fancy with the command line so you can just run them as Python scripts.  For example:
```bash
python experiment.py
```

There are also some tests in `simulation.py` that you can run with pytest:
```bash
python -m pytest simulation.py
python -m pytest detector.py
python -m pytest optimization.py
```

A few directories are automaticly generated sometimes.  Specificly:
* `figures/` is where all generated plots go.
* `results/` is where caches and calculated pareto fronts go.
* `run/` is where grasshopper is actually run, so that's where you'll find its raw outputs and any WRL files.

## Dependencies

The only dependency is Grasshopper.
Download my special version from [github.com/jkunimune/grasshopper](https://github.com/jkunimune/grasshopper), build and install it, and put the `grasshopper` executable on your path.

## Installation

I mean there's no installation needed for this repo but here is some advice for installing Grasshopper.

This will require Make and CMake.  If you're on the engaging cluster, CMake is part of a module that's not loaded by default, so make sure you load that (and its dependency, gcc) first.
```bash
module load gcc
module load cmake
```

It's often recommended that you install stuff like this in a Python virtualenv,
as that helps insulate different projects from each other in case they have different version requirements, and helps to avoid unexpected problems when working on one project breaks another.
However, it's not perfect, as virtualenvs won't save you from ORCD "maintenance", or from differences between nodes (like the fact that none of the sched_mit_psfc nodes seem to have GLIBC_2.27),
so I'd hardly call it a necessity.

### Using CMake (I hate software developers)
First of all, if you haven't used CMake, you need to use it thrice here, and I hate it because it's terrible so I'm just going to summarize CMake here.
In the year 2000, computer programmers had invented the computer program but hadn't yet invented computer programs that do two things in sequence.
So instead of shipping software with a script to install the software like modern Python libraries, they shipped it with a bunch of folders full of files that you install in three separate steps using two separate build tools.
And lots of C++ libraries still use this because everything about C++ is terrible.

First, you create a "build" directory in which you'll dump all of the trash that needs to be passed between the build tools.
```bash
mkdir program-build
```
Then you run CMake to configure the source code into the build directory, and pass most of your compilation options using the `-D` flag.
I don't know what "D" stands for so stop asking.
One of the more important compilation options is `CMAKE_INSTALL_PREFIX` which is the folder where you want to put the built binaries and libraries.
If you leave it blank it'll put them somewhere high up in your file system where they're hidden away and presumably on your paths,
but then you'll need to use `sudo` when you install.  If you don't have super-user rights, you'll have to specify a different directory to which you have write access.
The locations of dependencies are also often compilation options.
```bash
cd program-build
cmake -D OPTION=ON -D ANOTHER_OPTION=OFF -D CMAKE_INSTALL_PREFIX=~/program-install ~/program-src
```
Then you run regular Make to build the binaries and libraries.
```bash
make
```
Then you run regular Make in "install" mode to move the binaries and libraries from wherever it put them into the correct folder.
```bash
make install
```

If either of the Make steps gets interrupted or you make a mistake and have to start over, make sure to call Make in "clean" mode to make it overwrite its last attempt rather than trying and invariably failing to reuse it.
```bash
make clean
```

You also have to manually clean up after CMake by deleting the build directory.  It's not strictly necessary since unlike Make, CMake is actually willing to overwrite things, but it saves disk space.
```bash
rm --recursive --force program-build
```

### Installing Xerces

First, you need Apache Xerces, an XML parser, which is a prerequisite for Geant4 with GDML, which is a prerequisite for Grasshopper.
This one doesn't require any weird CMake arguments.

```bash
mkdir ~/xerces-build
cd ~/xerces-build
cmake -D CMAKE_INSTALL_PREFIX=~/xerces-install ~/xerces-build
make
make install
```

After it's installed, if you changed the install directory, you need to add the install's library subdirectory to your library path.
```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/xerces-install/lib64
```
Note that sometimes the library subdirectory is `lib/` and sometimes it's `lib64/`.
I don't know what determines when it's which; you just have to look inside the installation and check the name of the folder that contains the shared object files.

### Installing ROOT

Next you need to install ROOT, a memory-efficient file format for large data files that Grasshopper uses.
You can theoretically install Grasshopper without ROOT, but you have to manually edit the `CMakeLists.txt` file, and the text output files can get pretty unweildy even for relatively modest simulations so I'll assume that you want ROOT.
Luckily, they serve precompiled binaries that you can just download from the ROOT website.

You do have to add the binaries to your path every time you use ROOT.
It ships with a script to do this automatically, so I recommend adding it to your `~/.bashrc`.

```bash
echo 'source ~/root/bin/thisroot.sh' >> ~/.bashrc
```

For some reason, even though it's literally just a file format, ROOT has a _ton_ of dependencies.
The ROOT website is supposed to tell you what those dependencies _are_, but instead the dependency page is a 404 error,
so you have to use the Wayback machine to see them.
Thankfully, all of the dependencies are on apt, so on Ubuntu and Debian you can install them like so:
```bash
sudo apt install binutils cmake dpkg-dev g++ gcc libssl-dev git libx11-dev libxext-dev libxft-dev libxpm-dev python3 libtbb-dev libvdt-dev libgif-dev
```

### Installing Geant4

Now you need to install Geant4.  Download the source, then configure it with CMake, then build it with Make, then install it with Make.
There are many CMake options, but the important ones are:
* `GEANT4_USE_GDML` which Grasshopper requires be set to `ON`
* `GEANT4_INSTALL_DATA` which must be set to `ON`, unless you don't want data which I guess is the default for some reason?
* `GEANT4_USE_SYSTEM_EXPAT` which must be set to `OFF` so that it uses its included install of Expat (this isn't needed if Expat is available on your machine, which it often is, but like why not just use the version that's known to work with Geant4?)
* `GEANT4_BUILD_MULTITHREADED` which you presumably want `ON`, especially if you're building on a cluster
* `CMAKE_PREFIX_PATH` which must point to Xerces if Xerces wasn't installed in the default place

The build step takes a while here, so you might want to move it into a Slurm partition if you're on a shared computing cluster.

```bash
mkdir ~/geant4-build
cd ~/geant4-build
cmake -D GEANT4_USE_GDML=ON -D GEANT4_INSTALL_DATA=ON -D GEANT4_BUILD_MULTITHREADED=ON -D GEANT4_USE_SYSTEM_EXPAT=OFF -D CMAKE_PREFIX_PATH=~/xerces-install -D CMAKE_INSTALL_PREFIX=~/geant4-install ~/geant4-src
sbatch --time=1:00:00 --cpus-per-task=64 --wrap="make && make install"
```

After it's installed, if you changed the install directory, you need to add the install's library subdirectory to your library path.
```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/geant4-install/lib64
```
Note that sometimes the library subdirectory is `lib/` and sometimes it's `lib64/`.
I don't know what determines when it's which; you just have to look inside the installation and check the name of the folder that contains the shared object files.

### Installing Grasshopper

Finally, Grasshopper.  Download the source, then configure it with CMake, then build it with Make, then install it with Make.
The relevant CMake options are:
* `XercesC_LIBRARY` which should point to the installed Xerces shared object file, if Xerces wasn't installed in the default place
* `XercesC_INCLUDE_DIR` which should point to the `include/` subfolder of the Xerces installation, if Xerces wasn't installed in the default place
* `XercesC_VERSION` which should be set to the version of Xerces you installed, if Xerces wasn't installed in the default place
* `ROOT_DIR` which should point to the `cmake` subfolder of the ROOT installation
* `Geant4_DIR` which should point to the `lib/cmake/Geant4/` or `lib64/cmake/Geant4/` subfolder of the Geant4 installation if Geant4 wasn't installed in the default place.

Areg says you also need to pass a `-jN` flag to Make to specify how many cores it can use, but you don't need to do that as long as you're either in a partition or on a personal device.
Just let it infer the number of cores you have (this is one of the few actually good defaults).

```bash
mkdir ~/grasshopper-build
cd ~/grasshopper-build
cmake -D XercesC_LIBRARY=~/xerces-install/lib64/libxerces-c.so -D XercesC_INCLUDE_DIR=~/xerces-install/include -D XercesC_VERSION=3.3 -D ROOT_DIR=~/root/cmake -D Geant4_DIR=~/geant4-install/lib64/cmake/Geant4 -D CMAKE_INSTALL_PREFIX=~/grasshopper-install ~/grasshopper-src
make
make install
```

After it's installed, you need to manually add the Grasshopper executable to your path.  For example:
```bash
export PATH=$PATH:~/grasshopper-install/bin
```

Once this is done, you can remove all of the build directories, plus all of the source codes if you don't plan to make changes.

To test if it's installed correctly, simply call Grasshopper with no inputs.
If it yells at you for not passing inputs, it's working correctly.
```bash
grasshopper
```
