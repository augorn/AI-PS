$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$venvPython = Join-Path $root ".venv_ps\Scripts\python.exe"

function Test-ExternalCommand {
    param([string]$Name)
    return ($null -ne (Get-Command $Name -ErrorAction SilentlyContinue))
}

function Test-PythonInvocation {
    param(
        [string]$Command,
        [string[]]$Args
    )
    # In pwsh, native stderr can become terminating with ErrorActionPreference=Stop.
    # Temporarily disable that behavior for probing.
    $oldNativePref = $null
    $hasNativePref = Test-Path Variable:PSNativeCommandUseErrorActionPreference
    if ($hasNativePref) {
        $oldNativePref = $PSNativeCommandUseErrorActionPreference
        $PSNativeCommandUseErrorActionPreference = $false
    }
    try {
        & $Command @Args 1>$null 2>$null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
    finally {
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $oldNativePref
        }
    }
}

function Get-PythonRuntime {
    # Prefer exact versions via Windows launcher.
    if (Test-ExternalCommand "py") {
        $candidates = @("3.14", "3.13", "3.12", "3.11", "3.10", "3")
        foreach ($v in $candidates) {
            if (Test-PythonInvocation -Command "py" -Args @("-$v", "-c", "import sys")) {
                return @{
                    Kind = "py"
                    Command = "py"
                    Selector = "-$v"
                }
            }
        }
    }

    # Fallback to python/python3 in PATH.
    foreach ($bin in @("python", "python3")) {
        if (Test-ExternalCommand $bin) {
            if (Test-PythonInvocation -Command $bin -Args @("-c", "import sys")) {
                return @{
                    Kind = "direct"
                    Command = $bin
                    Selector = ""
                }
            }
        }
    }

    throw @"
No suitable Python runtime found.
Install Python 3.10+ and ensure one of these works in terminal:
  py -3.12 -c "import sys; print(sys.version)"
  python -c "import sys; print(sys.version)"
"@
}

function New-ProjectVenv {
    $runtime = Get-PythonRuntime
    if ($runtime.Kind -eq "py") {
        Write-Host "Creating virtual environment: .venv_ps ($($runtime.Command) $($runtime.Selector))"
        & $runtime.Command $runtime.Selector -m venv (Join-Path $root ".venv_ps")
    }
    else {
        Write-Host "Creating virtual environment: .venv_ps ($($runtime.Command))"
        & $runtime.Command -m venv (Join-Path $root ".venv_ps")
    }
}

function Test-VenvHealth {
    if (-not (Test-Path $venvPython)) {
        return $false
    }
    # A broken copied venv can emit stderr and fail before execution.
    # We must not stop the script here; failure means "recreate venv".
    $oldPref = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $venvPython -c "import sys; print(sys.executable)" 1>$null 2>$null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
    finally {
        $ErrorActionPreference = $oldPref
    }
}

if (-not (Test-VenvHealth)) {
    Write-Host "Virtual environment is missing or invalid. Recreating..."
    if (Test-Path (Join-Path $root ".venv_ps")) {
        Remove-Item -Recurse -Force (Join-Path $root ".venv_ps")
    }
    New-ProjectVenv
}

Write-Host "Installing/checking dependencies..."
& $venvPython -m pip install -r (Join-Path $root "requirements.txt")

$datasetPath = Join-Path $root "data\processed\acid_treatment_dataset.csv"
$modelPath = Join-Path $root "models\model.pkl"

if (-not (Test-Path $datasetPath)) {
    Write-Host "Building dataset..."
    & $venvPython (Join-Path $root "src\data_pipeline.py") --target-size 120000 --seed 42
}

if (-not (Test-Path $modelPath)) {
    Write-Host "Training model..."
    & $venvPython (Join-Path $root "src\train_model.py") --seed 42
}

function Get-FreePort {
    param(
        [int[]]$Candidates = @(8506, 8507, 8508, 8509, 8510)
    )
    foreach ($p in $Candidates) {
        $busy = netstat -ano | Select-String ":$p\s"
        if (-not $busy) {
            return $p
        }
    }
    throw "No free port found in candidate list: $($Candidates -join ', ')"
}

$port = Get-FreePort
Write-Host "Starting Streamlit dashboard..."
Write-Host "URL: http://localhost:$port"
& $venvPython -m streamlit run (Join-Path $root "app_dashboard.py") --server.port $port --server.headless true
