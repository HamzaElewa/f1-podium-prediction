# Runs every Milestone 3 evaluation and refreshes eval/results/.
# Needs: Neo4j running with the graph loaded, config.txt and .env filled in.
# Usage (from the project folder):  .\run_all_evals.ps1

Set-Location $PSScriptRoot
if (-not $env:VIRTUAL_ENV -and (Test-Path .\.venv\Scripts\Activate.ps1)) { & .\.venv\Scripts\Activate.ps1 }

$steps = @(
    @{ name = "Intent classifiers (rules, embedding, hybrid)"; args = @("-m", "eval.eval_intents");                          log = "run_intents.log" },
    @{ name = "QA pipeline + LLM comparison, prompt v1";      args = @("-m", "eval.eval_qa", "--llm", "--prompt", "v1");   log = "run_qa_v1.log" },
    @{ name = "QA pipeline + LLM comparison, prompt v2";      args = @("-m", "eval.eval_qa", "--llm", "--prompt", "v2");   log = "run_qa_v2.log" },
    @{ name = "Explanations, prompt e1 (before)";             args = @("-m", "eval.eval_explain", "--prompt", "e1");       log = "run_explain_e1.log" },
    @{ name = "Explanations, prompt e2 (after)";              args = @("-m", "eval.eval_explain", "--prompt", "e2");       log = "run_explain_e2.log" },
    @{ name = "Explanations, e1 vs e2";                       args = @("-m", "eval.eval_explain", "--compare");            log = "explain_compare.txt" },
    @{ name = "Qualitative sheet (deployed: zero-shot, v1)";  args = @("-m", "eval.qualitative_sheet", "--zero-shot", "--prompt", "v1"); log = "run_sheet.log" }
)

$failed = @()
$i = 0
foreach ($s in $steps) {
    $i++
    Write-Host ("[{0}/{1}] {2} ..." -f $i, $steps.Count, $s.name) -ForegroundColor Cyan
    $logPath = Join-Path "eval\results" $s.log
    $start = Get-Date
    & python -X utf8 @($s.args) 2>&1 | Out-File -FilePath $logPath -Encoding utf8   # UTF-8 so GitHub shows the logs as text
    $secs = [int]((Get-Date) - $start).TotalSeconds
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("      FAILED after {0}s - see {1}" -f $secs, $logPath) -ForegroundColor Red
        $failed += $s.name
    } else {
        Write-Host ("      done in {0}s" -f $secs) -ForegroundColor Green
    }
}

# outputs replaced by the _e1 / _e2 files
Remove-Item eval\results\explain_cases.csv, eval\results\explain_summary.csv, eval\results\run_explain.log -ErrorAction SilentlyContinue

Write-Host ""
if ($failed.Count -eq 0) {
    Write-Host "All steps finished. Results are in eval\results\." -ForegroundColor Green
} else {
    Write-Host ("Failed: " + ($failed -join "; ")) -ForegroundColor Red
}
