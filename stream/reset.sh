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
docker exec liveclip-postgres psql -U liveclip -qc \
  "TRUNCATE sessions, sentences, products, cards, clips, room_stats, llm_calls, raw_events RESTART IDENTITY CASCADE"
# made by the jobs on first use, so an older volume may not have it: drop it, J3 makes it again
docker exec liveclip-postgres psql -U liveclip -qc "DROP TABLE IF EXISTS viewer_questions"
$COMPOSE up -d --no-deps --force-recreate spark
# the export worker's consumer does not follow a deleted and recreated live.clips topic: restart it too
$COMPOSE up -d --no-deps --force-recreate export
echo "Reset done; wait until the 4 jobs print 'Started' (docker logs liveclip-spark), then replay."
