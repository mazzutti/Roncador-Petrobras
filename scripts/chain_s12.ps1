# Waits for chain_inv4 (ALL DONE / ABORTED in chain_inv4.log), then runs the s12 blind-well (LOWO) tests
# for the 2005 data: (1) current s11 configuration + smooth fluid models + recalibration ("recal"),
# (2) base ensemble with extra scores / confusion matrix ("metrics"). Results: work\experiments.json
$P = "C:\Users\Tiago Mazzutti\Desktop\Roncador-Petrobras"
$W = "E:\Roncador_FaciesGAN_petrelgrid\work"
Set-Location $P
$env:PYTHONPATH = "."
$env:FACIESGAN_GRID = "petrel"
$env:PYTHONIOENCODING = "utf-8"
$py = "$P\.venv\Scripts\python.exe"
$log = "$W\chain_s12.log"
"$(Get-Date -f 'dd/MM HH:mm') waiting for chain_inv4" | Out-File -Append -Encoding utf8 $log
while ($true) {
    $t = Get-Content "$W\chain_inv4.log" -Raw -ErrorAction SilentlyContinue
    if ($t -match "ALL DONE|ABORTED") { break }
    Start-Sleep -Seconds 120
}
if ($t -match "ABORTED") { "$(Get-Date -f 'dd/MM HH:mm') chain_inv4 aborted - s12 not run" | Out-File -Append -Encoding utf8 $log; exit 1 }
if (Test-Path "$W\experiments.json") { Move-Item "$W\experiments.json" "$W\experiments_old_$(Get-Date -f 'yyyyMMdd_HHmm').json" -Force }
foreach ($m in "recal", "metrics") {
    "$(Get-Date -f 'dd/MM HH:mm') start s12 $m" | Out-File -Append -Encoding utf8 $log
    cmd /c "`"$py`" -u -m faciesgan_export.s12_experiments $m > `"$W\s12_$m.log`" 2>&1"
    "$(Get-Date -f 'dd/MM HH:mm') end s12 $m exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
}
"$(Get-Date -f 'dd/MM HH:mm') ALL DONE" | Out-File -Append -Encoding utf8 $log
