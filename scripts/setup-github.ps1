param(
    [string]$RepoName = "voxforge-studio",
    [switch]$Private
)

$ErrorActionPreference = "Stop"

gh auth status | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Not logged into GitHub CLI. Run 'gh auth login' first."
}

$visibility = if ($Private) { "--private" } else { "--public" }
gh repo create $RepoName $visibility --source=. --remote=origin --push

Write-Host "Repository pushed! Enable GitHub Pages (Source: GitHub Actions) in Settings -> Pages."
