param(
    [string]$Python = "python"
)

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m pip install -r requirements.txt -r requirements-ml.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python verify_lightgbm.py
exit $LASTEXITCODE
