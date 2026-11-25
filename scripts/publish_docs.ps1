# Publishes the docs/ folder to the public repository mazzutti/Roncador-Petrobras-docs (GitHub Pages, branch
# main, root). The private repository keeps everything; the public one only receives the history of docs/.
#   powershell -ExecutionPolicy Bypass -File scripts\publish_docs.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (git remote | Select-String -SimpleMatch "docs-public")) {
    git remote add docs-public https://github.com/mazzutti/Roncador-Petrobras-docs.git
}
git subtree split --prefix docs -b pages
git push docs-public pages:main
