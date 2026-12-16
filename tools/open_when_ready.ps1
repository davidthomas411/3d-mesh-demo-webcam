# Opens the demo page in the default browser once the server answers (it returns 503 on /topology until the model is loaded).
# Started by run_demo.cmd; gives up after 10 minutes.
param([int]$Port = 8097)
$url = "http://127.0.0.1:$Port"
$deadline = (Get-Date).AddMinutes(10)
while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-WebRequest -Uri "$url/topology" -UseBasicParsing -TimeoutSec 3
        if ($r.StatusCode -eq 200) { Start-Process $url; exit 0 }
    } catch { }
    Start-Sleep -Seconds 3
}
