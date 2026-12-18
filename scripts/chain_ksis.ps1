# Branch ksis-macae: facies from KSis to Macae (framework FDM / Ksis / RO300_t / RO330sA_t / RO330sA_b /
# RO300_b / Macae). Runs from s03 in E:\Roncador_FaciesGAN_ksis (set below via FACIESGAN_WORK/OUT); the well
# database, ties and seismic cubes are copied from the main run (s01 / s02 / s02b unchanged). Nothing is
# written to E:\Roncador_FaciesGAN_petrelgrid or to the main project folder.
#   powershell -ExecutionPolicy Bypass -File scripts\chain_ksis.ps1
$P = "C:\Users\Tiago Mazzutti\Desktop\Roncador-Petrobras"   # was the ksis-macae worktree (removed 18/12/2026)
$M = "E:\Roncador_FaciesGAN_petrelgrid\work"          # main run (read only)
$W = "E:\Roncador_FaciesGAN_ksis\work"
Set-Location $P
$env:PYTHONPATH = "."
$env:FACIESGAN_GRID = "petrel"
$env:PYTHONIOENCODING = "utf-8"
foreach ($v in "FACIESGAN_FRAMEWORK", "FACIESGAN_FRAMEWORK_FULL", "FACIESGAN_INTERVAL", "FACIESGAN_OA_WELLS") {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
# explicit folders: since the merge into main the config default is E:\Roncador_FaciesGAN_petrelgrid
$env:FACIESGAN_WORK = $W
$env:FACIESGAN_OUT = "E:\Roncador_FaciesGAN_ksis\faciesgan_data"
$py = "C:\Users\Tiago Mazzutti\Desktop\Roncador-Petrobras\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $W | Out-Null
$log = "$W\chain_ksis.log"

function step($name, $argv) {
    "$(Get-Date -f 'dd/MM HH:mm') start $name" | Out-File -Append -Encoding utf8 $log
    $cmd = "`"$py`" -u -m " + ($argv -join " ") + " > `"$W\$name.log`" 2>&1"
    cmd /c $cmd
    $code = $LASTEXITCODE
    "$(Get-Date -f 'dd/MM HH:mm') end $name exit $code" | Out-File -Append -Encoding utf8 $log
    return ($code -eq 0)
}

"$(Get-Date -f 'dd/MM HH:mm') copy inputs from the main run" | Out-File -Append -Encoding utf8 $log
foreach ($f in "axes.npy", "wells.parquet", "well_heads.csv", "well_ties.csv", "petrel_target_grid.json",
               "seis_near.npy", "seis_mid.npy", "seis_far.npy", "seis_mask.npy") {
    if (Test-Path "$M\$f") { Copy-Item "$M\$f" "$W\$f" -Force }
}

$steps = @(
    @("s03", @("faciesgan_export.s03_model")),
    @("s04depth", @("faciesgan_export.s04_depth_export", "--depth-only")),
    @("s09", @("faciesgan_export.s09_inversion_prep")),
    @("s10", @("faciesgan_export.s10_inversion")),
    @("s11", @("faciesgan_export.s11_facies_ensemble")),
    @("s04", @("faciesgan_export.s04_depth_export", "--vtu-stride", "8,4,4")),
    @("s07", @("faciesgan_export.s07_well_qc")),
    @("s08", @("faciesgan_export.s08_plot3d")),
    @("s14", @("faciesgan_export.s14_segy_export")),
    @("s14twt", @("faciesgan_export.s14_segy_export", "--twt")),
    @("s14survey", @("faciesgan_export.s14_segy_export", "--survey")),
    @("s14prob", @("faciesgan_export.s14_segy_export", "--prob")),
    @("s12", @("faciesgan_export.s12_experiments", "contacts")),
    @("s11dump", @("faciesgan_export.s11_facies_ensemble", "--dump-section", "325"))
)
foreach ($s in $steps) {
    if (-not (step $s[0] $s[1])) { "$(Get-Date -f 'dd/MM HH:mm') ABORTED at $($s[0])" | Out-File -Append -Encoding utf8 $log; exit 1 }
}
"$(Get-Date -f 'dd/MM HH:mm') ALL DONE" | Out-File -Append -Encoding utf8 $log
