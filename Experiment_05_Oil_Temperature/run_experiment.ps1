param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
Push-Location $PSScriptRoot
try {
    foreach ($stage in @('audit', 'train', 'finalize', 'report')) {
        & $Python -u "src/$stage.py"
        if ($LASTEXITCODE -ne 0) { throw "Stage $stage failed with exit code $LASTEXITCODE" }
    }
    & $Python src/predict.py --check-only
    if ($LASTEXITCODE -ne 0) { throw 'Submission check failed' }
    & $Python src/predict.py --output results/submission_reproduced.csv
    if ($LASTEXITCODE -ne 0) { throw 'Saved-model prediction failed' }
    & $Python src/verify.py
    if ($LASTEXITCODE -ne 0) { throw 'Artifact verification failed' }
} finally {
    Pop-Location
}
