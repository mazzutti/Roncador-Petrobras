# 25/11/2026: framework FDM / RO300_t / RO330sA_t / RO330sA_b / RO300_b (config default) + O/A contacts in
# the s11 fluid model. Re-run from s03. The previous version (4 angles, 3-horizon framework) is kept:
# faciesgan_data -> faciesgan_data_v4ang (E:), work facies/framework -> *_v4ang.
# Log: E:\Roncador_FaciesGAN_petrelgrid\work\chain_3b.log
$P = "C:\Users\Tiago Mazzutti\Desktop\Roncador-Petrobras"
$W = "E:\Roncador_FaciesGAN_petrelgrid\work"
$E = "E:\Roncador_FaciesGAN_petrelgrid"
Set-Location $P
$env:PYTHONPATH = "."
$env:FACIESGAN_GRID = "petrel"
$env:PYTHONIOENCODING = "utf-8"
foreach ($v in "FACIESGAN_WORK", "FACIESGAN_FRAMEWORK", "FACIESGAN_FRAMEWORK_FULL", "FACIESGAN_INTERVAL", "FACIESGAN_OA_WELLS", "FACIESGAN_SEISMIC") {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$py = "$P\.venv\Scripts\python.exe"
$log = "$W\chain_3b.log"

function step($name, $argv) {
    "$(Get-Date -f 'dd/MM HH:mm') start $name" | Out-File -Append -Encoding utf8 $log
    $cmd = "`"$py`" -u -m " + ($argv -join " ") + " > `"$W\$name.log`" 2>&1"
    cmd /c $cmd
    $code = $LASTEXITCODE
    "$(Get-Date -f 'dd/MM HH:mm') end $name exit $code" | Out-File -Append -Encoding utf8 $log
    return ($code -eq 0)
}

"$(Get-Date -f 'dd/MM HH:mm') backup previous version" | Out-File -Append -Encoding utf8 $log
robocopy "$E\faciesgan_data" "$E\faciesgan_data_v4ang" /E /NFL /NDL /NJH /NJS /NP | Out-Null
foreach ($n in "framework.npz", "time_FAC4.npy", "time_FAC7.npy", "experiments.json", "validation.json") {
    if (Test-Path "$W\$n") { Copy-Item "$W\$n" "$W\$([IO.Path]::GetFileNameWithoutExtension($n))_v4ang$([IO.Path]::GetExtension($n))" -Force }
}
# s11 keeps the s03 classifier facies as *_gbc only if absent: remove them so the new s03 ones are kept
Remove-Item "$W\time_FAC7_gbc.npy", "$W\time_FAC4_gbc.npy" -ErrorAction SilentlyContinue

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

"$(Get-Date -f 'dd/MM HH:mm') start copy to project" | Out-File -Append -Encoding utf8 $log
robocopy "$E\faciesgan_data" "$P\faciesgan_data" /E /NFL /NDL /NJH /NJS /NP | Out-Null
"$(Get-Date -f 'dd/MM HH:mm') ALL DONE (robocopy exit $LASTEXITCODE)" | Out-File -Append -Encoding utf8 $log
