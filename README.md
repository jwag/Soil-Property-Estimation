# Installation

## Python
Vortex currently requires python 3.8.x. The last windows installer for python is [3.8.10](https://www.python.org/ftp/python/3.8.10/python-3.8.10-amd64.exe).
Install the 64 bit version and select add Python 3.8 to PATH.
## Vortex
Install Vortex version 2024.9 or later and add edit the User environmental variable PYTHONPATH to point to the Vortex Python3 modules(Vortex and vxatp3). 
```
PYTHONPATH=C:\CM Labs\Vortex Studio 2024.9\bin
```
## Soil Property Estimation

1. First clone the repo and install the submodules
    ```bash
    git clone git@public.git.erdc.dren.mil:erdc_robotics/earthmoving/soil-property-estimation.git
    git checkout soil_mapping
    git submodule update --init --recursive
    ```

2. Setup a virtual environment.
    In Powershell:

    ```powershell
    python -m venv ./soil_venv --system-site-packages --symlinks
    ```
    OR if extending existing virtual environment
    ```bash
    virtualenv -p existing_venv_path/bin/python soil_venv
    realpath existing_venv_path/lib/python3.6/site-packages > soil_venv/lib/python3.6/site-packages/base_venv.pth
    ```

3. Activate it

    ```powershel
    soil_venv/Scripts/Activate.ps1
    ```
    If you get an error saying "Activate.ps1 cannot be loaded because running scripts is disabled on this system." Then open powershell as an admin and run this
    ```powershell
    Set-ExecutionPolicy -ExecutionPolicy Unrestricted
    ```

4. Open a powershell terminal in VS-Code and install the python module

    ```powershell
    cd gym-simple-blade
    pip install -e .
    ```
    If you want to support more AI gym environments try following [this post](https://towardsdatascience.com/how-to-install-openai-gym-in-a-windows-environment-338969e24d30).

5. Install dependencies
    Sounds like this may be easier using conda as opposed to straight pip, but IDK.
    May not need simple_blade one necessary given the setup stuff in gym_simple_blade. taken care of below
    ```powershell
    pip install -r gym-simple-blade/requirements_simple_blade.txt
    ```

    Install the proper version of PyTorch by using [this website](https://pytorch.org/get-started/locally/).
    Select a version of Cuda and make a note of this  e.g. 12.4
    Make sure you have activated the virtual environment
    It should give you a command like
    ```powershell
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    ```

    Install elevation mapping cupy and dependencies
    ```powershell
    pip install cupy-cuda12x or maybe pip install -U cupy
    cd elevation_mapping_cupy
    pip install -e .
    pip install ruamel.yaml
    pip install pyyaml
    pip install shapely==1.7.1
    pip install simple_parsing
    pip install scipy
    pip install -U scikit-learn
    pip install gitpython
    pip install trimesh[easy] (This should install embreex which enables fatster ray casting, but if not see next line)
    pip install embreex
    pip install lightning
    pip install pandas
    pip install -U tensorboard
    ```

    Not sure this is necessary, but trying to get cupy to work
    ```powershell
    python -m cupyx.tools.install_library --cuda 12.x --library cutensor
    ```

    Instal MVSC Microsoft Visual C++ 14 or greater [https://visualstudio.microsoft.com/visual-cpp-build-tools/](here). just select C++ desctop app in installer.

    If gym_simple_blade is not being parsed properly by pylance then right click and select quick fix add to interpreter path.

    Install [cuda-toolkit](https://developer.nvidia.com/cuda-12-4-0-download-archive) (cupy won't import properly without it eventhough torch is packaged with it).
    Make sure to use the same version as is assumed for cupy and pytorch

6. Test the gym environment by running:

    ```powershell
    python test_simple_blade_env.py
    ```

7. Deactivate virtual environment with:

    ```powershell
    deactivate
    ```
## PyTorch
TODO: Replace with PyTorch instructions
Follow [these instruction](https://shawnhymel.com/1961/how-to-install-tensorflow-with-gpu-support-on-windows/#:~:text=You%20will%20need%20an%20NVIDIA,image%20with%20GPU%2Dsupported%20TensorFlow.) to install CUDA, cuDNN, and tensorflow with gpu support.
However, I chose not to use anaconda and just use a virtual environment with the python 3.8 distribution I had installed previously.
