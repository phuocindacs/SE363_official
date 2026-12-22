#!/usr/bin/env bash
# Reset the Docker stream pipeline to an empty state before a fresh replay (run from the repo root, Git Bash ok):
#   bash stream/reset.sh            # stop spark, drop checkpoints, delete live.* topics, truncate result tables, start spark
# Keeps model_registry and the LLM cache (data/stream/llm_cache), so a replay does not pay for the same calls again.
set -euo pipefail
export MSYS_NO_PATHCONV=1
COMPOSE="docker compose -f docker/compose.yml"

$COMPOSE stop spark
rm -rf data/stream/checkpoints
for t in $(docker exec liveclip-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:29092 --list | grep '^live\.'); do
  docker exec liveclip-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:29092 --delete --topic "$t" >/dev/null
done
docker exec -i liveclip-postgres psql -U liveclip -q >/dev/null < stream/sql/v2.sql  # an old volume may lack the v2 tables
docker exec liveclip-postgres psql -U liveclip -qc \
  "TRUNCATE sessions, sentences, products, cards, clips, room_stats, llm_calls, raw_events, timeline_10s, comment_labels, alerts, alert_feedback RESTART IDENTITY CASCADE"
$COMPOSE up -d --no-deps --force-recreate spark
# the export worker's consumer does not follow a deleted and recreated live.clips topic: restart it too
$COMPOSE up -d --no-deps --force-recreate export
# v2 services (profile v2): only those in use, same reason
for s in timeline comment_intel live_coach speech_moderator frame_check; do
  if [ -n "$(docker ps -q -f name=liveclip-${s//_/-})" ]; then $COMPOSE --profile v2 up -d --no-deps --force-recreate $s; fi
done
echo "Reset done; wait until the 4 jobs print 'Started' (docker logs liveclip-spark), then replay."
