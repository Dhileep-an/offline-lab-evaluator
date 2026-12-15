$ErrorActionPreference = "Stop"

$ProjectDir = "D:\project\scratch\offline-lab-evaluator"
$RepoSlug = "Dhileep-an/offline-lab-evaluator"
$GitUser = "Dhileep-an"
$GitNoReplyEmail = "Dhileep-an@users.noreply.github.com"

Set-Location $ProjectDir

if (-not (Test-Path ".git")) {
    git init -b main
} else {
    git branch -M main
}

# Configure local repo identity to avoid GH007 email privacy push blocks
git config user.name $GitUser
git config user.email $GitNoReplyEmail

git add -A
$pending = git status --porcelain
if ($pending) {
    git commit -m "feat: Offline-First Exam & Lab Code Evaluator"
}

$hasGh = Get-Command gh -ErrorAction SilentlyContinue
if ($hasGh) {
    $repoExists = $false
    try {
        gh repo view $RepoSlug | Out-Null
        $repoExists = $true
    } catch {
        $repoExists = $false
    }

    if (-not $repoExists) {
        gh repo create $RepoSlug --public --source=. --remote=origin --push
    } else {
        $existingRemote = git remote get-url origin 2>$null
        if (-not $existingRemote) {
            git remote add origin "https://github.com/$RepoSlug.git"
        }
        git push -u origin main
    }

    Write-Host "Triggering GitHub Actions Pages workflow..." -ForegroundColor Cyan
    try {
        gh workflow run deploy.yml --repo $RepoSlug
    } catch {
        Write-Host "Push already triggers deploy.yml on main; check Actions tab if Pages needs enabling in repo settings." -ForegroundColor Yellow
    }
} else {
    $existingRemote = git remote get-url origin 2>$null
    if (-not $existingRemote) {
        git remote add origin "https://github.com/$RepoSlug.git"
    }
    git push -u origin main
}

Write-Host "Done! Live preview URL: https://dhileep-an.github.io/offline-lab-evaluator/" -ForegroundColor Green
