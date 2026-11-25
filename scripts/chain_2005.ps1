# Full rerun with the 2005 seismic (AVA_BF001B_2005, +9 ms) and only the LTrace horizons
# (framework FDM, RO300_t, RO300_b; interval RO300_t - RO300_b), Petrel grid. Then copy the outputs to
# the project folder. Log: E:\Roncador_FaciesGAN_petrelgrid\work\chain_2005.log (step logs: <step>.log)
$P = "C:\Users\Tiago Mazzutti\Desktop\Roncador-Petrobras"
$W = "E:\Roncador_FaciesGAN_petrelgrid\work"
Set-Location $P
$env:PYTHONPATH = "."
$env:FACIESGAN_GRID = "petrel"
$py = "$P\.venv\Scripts\python.exe"
$log = "$W\chain_2005.log"

function step($name, $argv) {
    "$(Get-Date -f 'dd/MM HH:mm') start $name" | Out-File -Append -Encoding utf8 $log
    $cmd = "`"$py`" -u -m " + ($argv -join " ") + " > `"$W\$name.log`" 2>&1"
    cmd /c $cmd
    $code = $LASTEXITCODE
    "$(Get-Date -f 'dd/MM HH:mm') end $name exit $code" | Out-File -Append -Encoding utf8 $log
    return ($code -eq 0)
}

# well data for s01 (only in the default work folder)
if (-not (Test-Path "$W\roncador_wells")) {
    robocopy "$P\faciesgan_work\roncador_wells" "$W\roncador_wells" /E /NFL /NDL /NJH /NJS /NP | Out-Null
}

$steps = @(
    @("s02", @("faciesgan_export.s02_seismic")),
    @("s01", @("faciesgan_export.s01_wells")),
    @("s02b", @("faciesgan_export.s02b_well_tie")),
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
    @("s14prob", @("faciesgan_export.s14_segy_export", "--prob"))
)
foreach ($s in $steps) {
    if (-not (step $s[0] $s[1])) { "$(Get-Date -f 'dd/MM HH:mm') ABORTED at $($s[0])" | Out-File -Append -Encoding utf8 $log; exit 1 }
}

"$(Get-Date -f 'dd/MM HH:mm') start copy to project" | Out-File -Append -Encoding utf8 $log
robocopy "E:\Roncador_FaciesGAN_petrelgrid\faciesgan_data" "$P\faciesgan_data" /E /NFL /NDL /NJH /NJS /NP | Out-Null
"$(Get-Date -f 'dd/MM HH:mm') ALL DONE (robocopy exit $LASTEXITCODE)" | Out-File -Append -Encoding utf8 $log
