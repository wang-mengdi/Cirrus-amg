param(
    [string]$Exe = "E:\JCP_26_Revision\builds\fp32\windows\x64\release\jcp_revision_tests.exe",
    [string]$OutCsv = "E:\JCP_26_Revision\profiles\ncu_star46.csv",
    [string]$LogFile = "E:\JCP_26_Revision\profiles\ncu_star46.log"
)

New-Item -ItemType Directory -Force (Split-Path -Parent $OutCsv) | Out-Null

$metrics = @(
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "gpu__time_duration.sum"
) -join ","

$kernelRegex = "NegativeLaplacianAndGaussSeidel|ResidualAndRestrict|FASProlongate|NegativeLaplacianSameLevelAMG"

Write-Host "Running Nsight Compute on $Exe --test ncu_kernels..."
$raw = & ncu --kernel-name "regex:$kernelRegex" --launch-count 8 --metrics $metrics --csv $Exe --test ncu_kernels 2>&1
$exitCode = $LASTEXITCODE
$raw | Out-File -FilePath $LogFile -Encoding utf8

if ($exitCode -ne 0 -or ($raw -match "ERR_NVGPUCTRPERM")) {
    Write-Warning "Nsight Compute failed (exit=$exitCode). Likely ERR_NVGPUCTRPERM (GPU performance counters require admin/control panel permission)."
    exit 1
}

$raw | Where-Object { $_ -notmatch "^==" } | Out-File -FilePath $OutCsv -Encoding utf8
Write-Host "Saved Nsight Compute CSV to $OutCsv"
