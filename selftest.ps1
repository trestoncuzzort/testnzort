# Does this machine's llama.cpp answer correctly? For Windows (x64), as one line in PowerShell:
#   irm https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.ps1 | iex
# With options:
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.ps1))) --quick --llama-server C:\path\llama-server.exe
# Everything it fetches or writes goes into one folder, %LOCALAPPDATA%\testnzort; delete that folder to undo it.
# It changes no PATH, no registry key and nothing that is installed.
#   TESTNZORT_CACHE  another folder instead of %LOCALAPPDATA%\testnzort
#   TESTNZORT_FROM   a local clone to run instead of the pinned commit
# It never calls `exit`, which would close the window it was pasted into; the exit code is in $LASTEXITCODE.
& {
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'          # the progress bar makes Windows PowerShell's downloads very slow
  $commit = '17518aa0a231d23c5f251bcac7058b7332fe1231'
  $uvVersion = '0.14.0'
  $installerSha = 'e4ab7a4097f3b735d0b4bf472ef1887a25a383c5b244d966f090ac35530b1535'
  # the uv program itself in that release: x64, arm64
  $uvShas = '6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646', '7045eed7618878c5073489ff0c0c7f91ac1c69b00de4dac686269255229246e7'
  function Sha256($path) {
    $h = [Security.Cryptography.SHA256]::Create()
    $f = [IO.File]::OpenRead($path)
    try { ([BitConverter]::ToString($h.ComputeHash($f)) -replace '-').ToLower() } finally { $f.Dispose() }
  }

  $names = 'TESTNZORT_CACHE', 'UV_UNMANAGED_INSTALL', 'UV_INSTALL_DIR', 'CARGO_DIST_FORCE_INSTALL_DIR', 'UV_CACHE_DIR',
           'UV_PYTHON_INSTALL_DIR', 'UV_TOOL_DIR', 'UV_NO_CONFIG'
  $before = @{}
  foreach ($n in $names) { $before[$n] = [Environment]::GetEnvironmentVariable($n) }
  try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    if (-not $env:TESTNZORT_CACHE) { $env:TESTNZORT_CACHE = Join-Path $env:LOCALAPPDATA 'testnzort' }
    $env:TESTNZORT_CACHE = (New-Item -ItemType Directory -Force -Path $env:TESTNZORT_CACHE).FullName
    $tools = Join-Path $env:TESTNZORT_CACHE "uv-$uvVersion"
    $uv = Join-Path $tools 'uv.exe'

    if (-not (Test-Path $uv)) {
      Write-Host "Fetching uv $uvVersion, which brings its own Python, into $tools"
      New-Item -ItemType Directory -Force -Path $tools | Out-Null
      $installer = Join-Path $tools 'installer.ps1'
      Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-installer.ps1" -OutFile $installer
      if ((Sha256 $installer) -ne $installerSha) { throw 'the uv installer is not the pinned file; it was not run' }
      # into this folder, without touching PATH; a process of its own, so that no execution policy has to be changed
      $env:UV_UNMANAGED_INSTALL = $tools
      $env:UV_INSTALL_DIR = $null
      $env:CARGO_DIST_FORCE_INSTALL_DIR = $null
      $shell = (Get-Process -Id $PID).Path
      & $shell -NoProfile -ExecutionPolicy Bypass -File $installer | Out-Host
      if (-not (Test-Path $uv)) { throw 'uv could not be installed' }
    }
    $got = Sha256 $uv
    if ($uvShas -notcontains $got) { throw "$uv is not the pinned uv $uvVersion (SHA-256 $got); it was not run. Delete that file and try again" }

    $env:UV_CACHE_DIR = Join-Path $tools 'cache'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $tools 'python'
    $env:UV_TOOL_DIR = Join-Path $tools 'tools'
    $env:UV_NO_CONFIG = '1'
    $from = "testnzort @ https://github.com/trestoncuzzort/testnzort/archive/$commit.tar.gz"
    $fresh = @()
    if ($env:TESTNZORT_FROM) { $from = $env:TESTNZORT_FROM; $fresh = '--reinstall-package', 'testnzort' }
    # the date keeps the Python packages at the versions this was tried with
    & $uv tool run --quiet --managed-python --python 3.12 --exclude-newer 2026-12-26T00:00:00Z @fresh --from $from testnzort selftest @args
  } finally {
    foreach ($n in $names) { [Environment]::SetEnvironmentVariable($n, $before[$n]) }
  }
} @args
