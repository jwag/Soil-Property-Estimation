# Installation

## Vortex
Install Vortex version 2023.1 or later and add edit the User environmental variable PYTHONPATH to point to the Vortex Python3 modules(Vortex and vxatp3)
```
PYTHONPATH=C:\CM Labs\Vortex Studio 2023.1\bin
```
## Soil Property Estimation

1. First clone the repo and install the submodules
    ```bash
    git clone git@public.git.erdc.dren.mil:erdc_robotics/earthmoving/soil-property-estimation.git
    git submodule init
    git submodule update
    ```

2. Setup a virtual environment.
    In Powershell:

    ```powershell
    python -m venv ./soil_venv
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

4. Install dependencies

4. Open a powershell terminal in VS-Code and install the python module

    ```powershell
    cd gym-simple-blade
    pip install -e .
    ```
    If you want to support more AI gym environments try following [this post](https://towardsdatascience.com/how-to-install-openai-gym-in-a-windows-environment-338969e24d30).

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
