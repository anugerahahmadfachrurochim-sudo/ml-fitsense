$ErrorActionPreference = "Stop"

# The pinned scientific stack (numpy, pandas, scikit-learn) only has wheels for
# Python 3.11-3.13. Running on a newer Python forces a source build that fails.
$supported = @("3.11", "3.12", "3.13")
$venv = ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    $base = (Get-Command python).Source
    $version = & $base -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($version -notin $supported) {
        throw "Python $version is not supported by the pinned ML stack. Install Python 3.11-3.13 and put it first on PATH."
    }
    & $base -m venv $venv
}

$version = & $venvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($version -notin $supported) {
    throw "The existing .venv uses Python $version. Delete .venv and rerun with Python 3.11-3.13."
}

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt
& $venvPython generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv
& $venvPython train.py --input data/activity_health_dataset.csv --output models
& $venvPython -m pytest
