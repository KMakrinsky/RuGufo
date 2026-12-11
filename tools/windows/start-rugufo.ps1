param([int]$Port = 8091, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$ruRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$ruState = Join-Path $env:LOCALAPPDATA 'RuGufo'
$ruUrl = "http://127.0.0.1:$Port/"
try {
    $ruExisting = $null
    try { $ruExisting = Invoke-WebRequest $ruUrl -UseBasicParsing -TimeoutSec 1 } catch {}
    if ($ruExisting) {
        if (-not $ruExisting.Content.Contains('RuGufo')) { throw "Port $Port belongs to another application." }
        if (-not $NoBrowser) { Start-Process $ruUrl }
        return
    }
    $ruPython = Join-Path $ruRoot 'python/python.exe'
    if (-not (Test-Path -LiteralPath $ruPython)) {
        $ruPython = Join-Path $ruRoot 'build/gui-env/Scripts/python.exe'
    }
    if (-not (Test-Path -LiteralPath $ruPython)) {
        throw 'Launcher Python is missing. Use the complete RuGufo preview package, or prepare build/gui-env as described in tools/gui/README.md.'
    }
    New-Item -ItemType Directory -Force $ruState | Out-Null
    $ruArguments = @(('"' + (Join-Path $ruRoot 'tools/gui/server.py') + '"'), '--port', "$Port",
                     '--config', ('"' + (Join-Path $ruState 'launcher.json') + '"'))
    if ($NoBrowser) { $ruArguments += '--no-browser' }
    $ruProcess = Start-Process -FilePath $ruPython -ArgumentList $ruArguments -WorkingDirectory $ruRoot `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $ruState 'launcher.stdout.log') `
        -RedirectStandardError (Join-Path $ruState 'launcher.stderr.log')
    $ruDeadline = [DateTime]::UtcNow.AddSeconds(15)
    do {
        Start-Sleep -Milliseconds 250
        $ruProcess.Refresh()
        if ($ruProcess.HasExited) { throw "Launcher exited. See $ruState\launcher.stderr.log" }
        try {
            $ruPage = Invoke-WebRequest $ruUrl -UseBasicParsing -TimeoutSec 1
            if ($ruPage.Content.Contains('RuGufo')) { return }
        } catch {}
    } while ([DateTime]::UtcNow -lt $ruDeadline)
    throw "Launcher did not become ready. See $ruState\launcher.stderr.log"
} catch {
    if ($NoBrowser) { throw }
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'RuGufo', 'OK', 'Error') | Out-Null
    exit 1
}
