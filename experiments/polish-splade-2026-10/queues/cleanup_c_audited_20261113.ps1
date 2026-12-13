param([ValidateSet('Repository','Translation')][string]$Scope = 'Repository')
$ErrorActionPreference = 'Stop'
$repoRoot = 'C:\work\embedder-training-v2'
$translationRoot = 'C:\work\translate-context-relevance-datasets'
$expRoot = Join-Path $repoRoot 'experiments\polish-splade-2026-10'
$candidates = Get-Content -LiteralPath (Join-Path $expRoot 'results\data\disk-cleanup-candidates-20261113.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$inventory = Get-Content -LiteralPath (Join-Path $expRoot 'results\data\disk-inventory-20261113.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$inventoryFiles = @($inventory.roots.repository.large_files) + @($inventory.roots.translation.large_files)
$intendedRoot = if ($Scope -eq 'Repository') { $repoRoot } else { $translationRoot }
function Convert-AuditedPath([string]$linuxPath) {
    if (-not $linuxPath.StartsWith('/mnt/c/')) { throw "Not a C drive path: $linuxPath" }
    return [IO.Path]::GetFullPath(('C:\' + $linuxPath.Substring(7).Replace('/', '\')))
}
function Assert-Unchanged([string]$linuxPath) {
    $record = @($inventoryFiles | Where-Object { $_.path -ceq $linuxPath })
    if ($record.Count -ne 1) { throw "Missing unique inventory entry: $linuxPath" }
    $item = Get-Item -LiteralPath (Convert-AuditedPath $linuxPath) -Force
    $unixTime = ([DateTimeOffset]$item.LastWriteTimeUtc).ToUnixTimeMilliseconds() / 1000.0
    if ($item.Length -ne $record[0].bytes -or [Math]::Abs($unixTime - $record[0].mtime) -gt 0.01) { throw "Changed since audit: $linuxPath" }
}
$targets = @()
foreach ($candidate in $candidates.recommendations) {
    if ($candidate.group -notlike 'C:*') { continue }
    $absolute = Convert-AuditedPath $candidate.path
    if (-not $absolute.StartsWith($intendedRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { continue }
    $resolved = (Resolve-Path -LiteralPath $absolute).ProviderPath
    if (-not $resolved.StartsWith($intendedRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Target escapes intended root: $resolved" }
    $item = Get-Item -LiteralPath $resolved -Force
    $ancestor = $item
    while ($null -ne $ancestor -and $ancestor.FullName -ne $intendedRoot) {
        if ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse target/ancestor: $($ancestor.FullName)" }
        $ancestor = if ($ancestor.PSIsContainer) { $ancestor.Parent } else { $ancestor.Directory }
    }
    if ($item.PSIsContainer) {
        $children = @(Get-ChildItem -LiteralPath $resolved -Force -Recurse)
        if (@($children | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) { throw "Reparse point inside directory: $resolved" }
        $size = ($children | Where-Object { -not $_.PSIsContainer } | Measure-Object -Property Length -Sum).Sum
        if ($size -ne $candidate.bytes) { throw "Directory changed since audit: $resolved" }
    } else {
        if ($item.Length -ne $candidate.bytes) { throw "Size changed: $resolved" }
        if ($item.Length -ge 1000000) { Assert-Unchanged $candidate.path }
    }
    $targets += [pscustomobject]@{ path = $resolved; bytes = $candidate.bytes; directory = [bool]$item.PSIsContainer; removed = $false }
}
if ($Scope -eq 'Translation') {
    Assert-Unchanged '/mnt/c/work/translate-context-relevance-datasets/out_pl/hotpotqa/qa_merged_outputs.jsonl'
    Assert-Unchanged '/mnt/c/work/translate-context-relevance-datasets/out_pl/clarin-ms-marco/translated-filters-partial.jsonl'
} else {
    foreach ($stem in @('s1','u-80k','mined-80k')) {
        $dataDir = Join-Path $repoRoot 'datasets\arms\mlm-followup-20261111'
        $marker = Get-Content -LiteralPath (Join-Path $dataDir ($stem + '-scored.jsonl.teacher.json')) -Raw | ConvertFrom-Json
        if ((Get-FileHash -LiteralPath (Join-Path $dataDir ($stem + '-raw.jsonl')) -Algorithm SHA256).Hash -ne $marker.input_sha256) { throw "Raw data changed: $stem" }
        if ((Get-FileHash -LiteralPath (Join-Path $dataDir ($stem + '-scored.jsonl')) -Algorithm SHA256).Hash -ne $marker.sha256) { throw "Final scores changed: $stem" }
    }
    $sourceHash = (Get-FileHash -LiteralPath (Join-Path $repoRoot 'datasets\arms\n5-plus-kj-mined-tens400.jsonl') -Algorithm SHA256).Hash
    if ($sourceHash -ne 'ca34728d757be5d2c3865fe2838ed9bfbac770f0910919de5526addd13c14b4a') { throw 'Active base dataset changed' }
}
$logPath = Join-Path $expRoot ('results\data\disk-cleanup-executed-20261113-' + $Scope.ToLowerInvariant() + '.json')
$freeBefore = (Get-PSDrive C).Free
$execution = [ordered]@{ scope = $Scope; started_at = (Get-Date).ToString('o'); free_before = $freeBefore; targets = $targets }
$execution | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $logPath -Encoding UTF8
foreach ($target in $targets) {
    if ($target.directory) { Remove-Item -LiteralPath $target.path -Recurse -Force } else { Remove-Item -LiteralPath $target.path -Force }
    if (Test-Path -LiteralPath $target.path) { throw "Target still exists: $($target.path)" }
    $target.removed = $true
    $execution | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $logPath -Encoding UTF8
}
$execution['finished_at'] = (Get-Date).ToString('o')
$execution['free_after'] = (Get-PSDrive C).Free
$execution | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $logPath -Encoding UTF8
[pscustomobject]@{ scope=$Scope; removed=$targets.Count; logical_bytes=($targets|Measure-Object bytes -Sum).Sum; free_before=$freeBefore; free_after=$execution.free_after; log=$logPath } | ConvertTo-Json
