param(
    [switch]$SelfTest,
    [switch]$RunTests,
    [switch]$HeadlessV3,
    [string]$Config = "tv_mbir_ct_recon/examples/zsharded_admm_a5000.yaml",
    [string]$Gpus = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$micromamba = Join-Path $root ".tools\micromamba_pkg\Library\bin\micromamba.exe"
$mambaRoot = Join-Path $root ".micromamba"

if (-not (Test-Path $micromamba)) {
    throw "Micromamba was not found at $micromamba"
}

$env:MAMBA_ROOT_PREFIX = $mambaRoot

$command = @("run", "-n", "tomoanchor-v3", "python")

if ($SelfTest) {
    $command += @("mbir.py", "--self-test")
} elseif ($RunTests) {
    $command += @("-m", "pytest", "tv_mbir_ct_recon/tests", "-q")
} elseif ($HeadlessV3) {
    $command += @(
        "tomoanchor_gpu_v3.py",
        "--config", $Config,
        "--solver", "tigre_zsharded_admm_gmres",
        "--v3-residency", "auto",
        "--run-mbir"
    )
    if ($Gpus) {
        $command += @("--gpus", $Gpus)
    }
} else {
    $command += @("mbir.py")
}

if ($RemainingArgs) {
    $command += $RemainingArgs
}

& $micromamba @command
exit $LASTEXITCODE
