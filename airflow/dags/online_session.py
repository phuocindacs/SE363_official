"""Airflow DAG `online_session`: one room from start to report (8/12, replaces the 27/11 sketch that never ran).

The streaming jobs (Spark J1-J4, export worker) run all the time in their own containers; this DAG is the lifecycle
around ONE room: feed it (replay of a recorded session), wait until every product is final and every clip is
exported, write the report, check what the LLM cost, and optionally push the report to Drive.

Trigger (UI "Trigger DAG w/ config", or CLI inside the container):
    airflow dags trigger online_session --conf '{"stream_id": "tt_prettyskin.vietnam_20261027_0922", "speed": 5}'
    # a room already running (live link or file opened from the web page): only wait + report
    airflow dags trigger online_session --conf '{"stream_id": "<room stream_id>", "replay": false, "timeout_min": 480}'

Params (conf overrides them):
  stream_id    recorded session in data/.cache/gdrive_LiveClip_raw/<id>/ (replay), or the running room's id
  replay       true: replay.py feeds Kafka under a new id <stream_id>__af<run time>, so earlier runs of the same session
               stay apart in Postgres and the export worker still finds the video (it cuts the id at "__")
  speed        replay speed; 5 is what J1 (PhoBERT x5 on CPU) keeps up with (27/11), 10 is too fast
  text         pw = PhoWhisper sentences, gip = Gipformer
  start, end   optional seconds of the session to replay ("" = all)
  timeout_min  how long to wait for the room to finish after the replay (exports of ~90 clips take a while)
  push_drive   copy the report folder and the exported clips (data/stream/clips/<run stream id>/, mp4 + jpg) to
               gdrive:LiveClip/online/<run stream id>/ (clips under clips/); off by default so test runs stay local
  push_video   with push_drive: also the full recording of a live room (21/12), merged into one video.mp4, with its
               comments and pins, to gdrive:LiveClip/online/<run stream id>/raw/

Tasks: check_services -> replay_session (skipped when replay is false) -> wait_and_report -> llm_cost_check ->
push_report_to_drive -> save_full_video (both skipped unless push_drive). Output: data/stream/report/<run stream id>/ (bao_cao.html = the whole room in one page, bang.md, bang.csv,
clips.csv, llm_cost.txt, airflow_run.json); clips stay where the export worker writes them, data/stream/clips/<id>/.
Rooms that end on their own (live link, video file from the web page, a replay started by hand) start this DAG by
themselves: stream/airflow_trigger.py runs next to Airflow in the same container, reads the room's "end" event on
live.sessions and triggers it with replay=false, run id room_end__<stream_id> (LIVECLIP_AUTO_PUSH_DRIVE sets push_drive).
Every task runs a repo script with the venv Python $LC_PY of the image (docker/airflow.Dockerfile); exit 99 = skipped.
"""
from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

# every task: repo as working dir (scripts resolve data/ from the repo root), venv Python, UTF-8 logs
PRE = "set -euo pipefail; cd /app/src; export PYTHONPATH=/app/src PYTHONIOENCODING=utf-8; "
RUN_SID = ("{% if params.replay %}{{ params.stream_id }}__af{{ ts_nodash | lower }}"
           "{% else %}{{ params.stream_id }}{% endif %}")
REPORT = "data/stream/report/" + RUN_SID
CLIPS = "data/stream/clips/" + RUN_SID  # export_worker.clip_output_path

with DAG(
    dag_id="online_session",
    description="One room: replay into Kafka -> wait for products and clips -> report -> LLM cost -> Drive",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "stream_id": Param("tt_prettyskin.vietnam_20261027_0922", type="string"),
        "replay": Param(True, type="boolean"),
        "speed": Param(5, type="number", minimum=0),
        "text": Param("pw", enum=["pw", "gip"]),
        "start": Param("", type="string", description="first second to replay, empty = start of the session"),
        "end": Param("", type="string", description="last second to replay, empty = end of the session"),
        "timeout_min": Param(90, type="integer", minimum=1),
        "push_drive": Param(False, type="boolean"),
        "push_video": Param(True, type="boolean"),
    },
    tags=["liveclip", "online"],
) as dag:
    check_services = BashOperator(
        task_id="check_services",
        bash_command=PRE + (
            '$LC_PY stream/init_topics.py --bootstrap "$KAFKA_BOOTSTRAP" --wait 60\n'
            "$LC_PY -c \"import sys; sys.path.insert(0, 'stream'); import common; "
            "c = common.get_pg_conn(); c.close(); print('Postgres OK')\"\n"
            "{% if params.replay %}"
            'test -f "data/.cache/gdrive_LiveClip_raw/{{ params.stream_id }}/'
            '{{ \'sentences_gip.json\' if params.text == \'gip\' else \'sentences.json\' }}" '
            '|| { echo "no sentences for {{ params.stream_id }} in data/.cache/gdrive_LiveClip_raw"; exit 1; }\n'
            "{% endif %}"
            'echo "run stream id: ' + RUN_SID + '"\n'
        ),
    )

    replay_session = BashOperator(
        task_id="replay_session",
        bash_command=PRE + (
            "{% if not params.replay %}"
            'echo "replay=false: room {{ params.stream_id }} is fed elsewhere (live or file room)"; exit 99\n'
            "{% endif %}"
            "$LC_PY stream/replay.py --sessions {{ params.stream_id }} --speed {{ params.speed }} "
            '--text {{ params.text }} --stream-suffix "__af{{ ts_nodash | lower }}" --bootstrap "$KAFKA_BOOTSTRAP"'
            "{% if params.start %} --start {{ params.start }}{% endif %}"
            "{% if params.end %} --end {{ params.end }}{% endif %}\n"
        ),
    )

    wait_and_report = BashOperator(
        task_id="wait_and_report",
        trigger_rule="none_failed",  # also after a skipped replay
        bash_command=PRE + (
            '$LC_PY stream/session_report.py --stream-id "' + RUN_SID + '" --wait '
            "--timeout {{ params.timeout_min * 60 }}\n"
            # 9/12: the whole room in one printable page for the shop (clips linked on this machine until pushed)
            '$LC_PY stream/report_html.py --stream-id "' + RUN_SID + '" --out "' + REPORT + '/bao_cao.html"\n'
            # 22/12 (v2): what to try next time; extra, so a failure here must not lose the report
            "set +e\n"
            '$LC_PY stream/insight.py --stream-id "' + RUN_SID + '" --pg-dsn "$POSTGRES_DSN" --out "' + REPORT + '"\n'
            '[ $? -eq 0 ] || echo "insight.py failed, the report above is complete"\n'
        ),
    )

    llm_cost_check = BashOperator(
        task_id="llm_cost_check",
        bash_command=PRE + (
            'mkdir -p "' + REPORT + '"\n'
            '$LC_PY stream/llm_cost.py check --pg-dsn "$POSTGRES_DSN" --cache data/stream/llm_cache '
            '--stream-id "' + RUN_SID + '" --out "' + REPORT + '/llm_cost.txt"\n'
            "cat > \"" + REPORT + "/airflow_run.json\" <<'EOF'\n"
            '{"dag_id": "{{ dag.dag_id }}", "run_id": "{{ run_id }}", "logical_date": "{{ ts }}", '
            '"stream_id": "' + RUN_SID + '", "source": "{{ params.stream_id }}", '
            '"replay": {{ params.replay | tojson }}, "speed": {{ params.speed | tojson }}, '
            '"text": "{{ params.text }}", "start": "{{ params.start }}", "end": "{{ params.end }}"}\n'
            "EOF\n"
            'ls -la "' + REPORT + '"\n'
        ),
    )

    push_report_to_drive = BashOperator(
        task_id="push_report_to_drive",
        bash_command=PRE + (
            "{% if not params.push_drive %}"
            'echo "push_drive=false: report stays in ' + REPORT + '"; exit 99\n'
            "{% endif %}"
            # /run/secrets is read-only and rclone saves the refreshed Drive token back into its config (8/12: "Failed
            # to save config ... read-only file system"), so work on a copy
            'cp "${RCLONE_CONFIG:-/run/secrets/rclone.conf}" /tmp/rclone.conf; export RCLONE_CONFIG=/tmp/rclone.conf\n'
            'rclone copy "' + REPORT + '" "gdrive:LiveClip/online/' + RUN_SID + '"\n'
            # 8/12: the exported clips too (mp4 + .jpg still of each), the files the shop actually posts
            'if [ -d "' + CLIPS + '" ]; then rclone copy "' + CLIPS + '" "gdrive:LiveClip/online/' + RUN_SID
            + '/clips"; else echo "no exported clips in ' + CLIPS + '"; fi\n'
            # 9/12: rebuild the one-page report with every clip linked to its file on Drive, then upload it
            '$LC_PY stream/report_html.py --stream-id "' + RUN_SID + '" --out "' + REPORT + '/bao_cao.html" '
            '--drive-clips "gdrive:LiveClip/online/' + RUN_SID + '/clips"\n'
            'rclone copy "' + REPORT + '/bao_cao.html" "gdrive:LiveClip/online/' + RUN_SID + '"\n'
            # count, not `| head`: with pipefail a listing longer than head's cut ends in SIGPIPE and fails the task
            'rclone lsf "gdrive:LiveClip/online/' + RUN_SID + '"\n'
            'echo "files on Drive: $(rclone lsf -R --files-only "gdrive:LiveClip/online/' + RUN_SID + '" | wc -l)"\n'
        ),
    )

    # 21/12: the recorder writes 5-minute parts to data/raw/<room>/ during the live (clips are cut from them), so the
    # whole video goes to Drive only after the room ended. Nothing is deleted on this machine.
    save_full_video = BashOperator(
        task_id="save_full_video",
        retries=2,
        bash_command=PRE + (
            "{% if not (params.push_drive and params.push_video) %}"
            'echo "push_drive/push_video=false: full video stays in data/raw/' + RUN_SID + '"; exit 99\n'
            "{% endif %}"
            'cp "${RCLONE_CONFIG:-/run/secrets/rclone.conf}" /tmp/rclone_video.conf; '
            "export RCLONE_CONFIG=/tmp/rclone_video.conf\n"
            '$LC_PY collect/save_video.py --stream-id "' + RUN_SID + '" '
            '--remote "gdrive:LiveClip/online/' + RUN_SID + '/raw"\n'
        ),
    )

    check_services >> replay_session >> wait_and_report >> llm_cost_check >> push_report_to_drive >> save_full_video
