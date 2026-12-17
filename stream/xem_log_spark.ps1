# Follow the Spark container log, keeping only the job lines ([J1]..[J4], [spark]) so the progress is readable
# (Spark's own INFO/WARN lines are dropped). Run from the repo root:  .\stream\xem_log_spark.ps1
docker logs -f --since 1m liveclip-spark 2>&1 | ForEach-Object { "$_" } | Select-String -Pattern '^\[(J[1-4]|spark)'
