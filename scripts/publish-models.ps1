# Publish the models to the Hugging Face Hub, from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts/publish-models.ps1 `
#       -Tag v1.3.0 -ExtraLightTag v1.0.0 -Message "Pruned tokenizer"
#
# -Tag            release of balticml/mmbert-small-support-triage
# -ExtraLightTag  release of balticml/mmbert-small-support-triage-extra-light
# -Message        commit message of the uploads; required with either tag
#
# For each tag given, the model's directory under artifacts/ is uploaded (int8 model, config,
# pruned tokenizer) and the tag created; a tag that already exists on the Hub is skipped, so a
# released tag never moves. Both model cards go to main on every run, with or without tags: a
# card can change after its tag, and an unchanged card makes no commit.
#
# Needs `hf auth login` with write access to balticml and the artifacts made by the steps in
# README (triage-export, then triage-prune-tokenizer). The widget pins the tags in web/config.js.
param(
    [string]$Tag,
    [string]$ExtraLightTag,
    [string]$Message
)
$ErrorActionPreference = "Stop"

$models = @(
    @{
        Repo = "balticml/mmbert-small-support-triage"
        Dir  = "artifacts/mmbert-small-support-triage"
        Card = "MODEL_CARD.md"
        Tag  = $Tag
    },
    @{
        Repo = "balticml/mmbert-small-support-triage-extra-light"
        Dir  = "artifacts/mmbert-small-support-triage-extra-light"
        Card = "MODEL_CARD_EXTRA_LIGHT.md"
        Tag  = $ExtraLightTag
    }
)

# hf writes progress and warnings to stderr; success or failure is read from the exit code.
function Invoke-Hf {
    $ErrorActionPreference = "Continue"
    & hf @args
    if ($LASTEXITCODE -ne 0) { throw "hf $($args -join ' ') failed with exit code $LASTEXITCODE" }
}

function Get-Tags($repo) {
    $ErrorActionPreference = "Continue"
    $out = & hf repos tag list $repo 2>$null
    if ($LASTEXITCODE -ne 0) { return @() }  # the repo does not exist yet
    return $out | Select-Object -Skip 1 | ForEach-Object { ($_ -split "\s+")[0] }
}

function Assert-File($path) {
    if (-not (Test-Path $path)) { throw "missing ${path}: run the export steps in README first" }
}

$releases = @($models | Where-Object { $_.Tag })
if ($releases.Count -gt 0 -and -not $Message) { throw "-Message is required with -Tag or -ExtraLightTag" }
foreach ($m in $releases) {
    Assert-File "$($m.Dir)/onnx/model_quantized.onnx"
    Assert-File "$($m.Dir)/tokenizer.full.json"  # written by triage-prune-tokenizer
}

Write-Host "Logged in as:"
Invoke-Hf auth whoami

foreach ($m in $releases) {
    if ((Get-Tags $m.Repo) -contains $m.Tag) {
        Write-Host "$($m.Repo) $($m.Tag): already published, skipped"
        continue
    }
    Invoke-Hf upload $m.Repo $m.Dir . --repo-type model `
        --exclude export.json --exclude onnx/model.onnx --exclude tokenizer.full.json `
        --commit-message $Message
    Invoke-Hf repos tag create $m.Repo $m.Tag
    Write-Host "$($m.Repo) $($m.Tag): uploaded and tagged"
}

foreach ($m in $models) {
    Invoke-Hf upload $m.Repo $m.Card README.md --repo-type model --commit-message "Model card"
}

Write-Host ""
Write-Host "Tags now:"
foreach ($m in $models) { Invoke-Hf repos tag list $m.Repo }
