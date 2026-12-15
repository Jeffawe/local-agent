#!/usr/bin/env bash
# Starts Open WebUI in a container, talking to the agent on port 8000.
#
#   --detach          run in the background
#   --name/--replace  a fixed name; replaces an older container of that name
#   --network=host    share this machine's network, so 127.0.0.1 reaches the agent
#   --volume          keep accounts and chats outside the container
#   HOST/PORT         listen only on this machine, at port 3000
#
# The ENABLE_..._GENERATION settings turn off extra model calls (chat titles and so on).
set -e

podman run --detach --replace --name open-webui \
  --network=host \
  --volume open-webui:/app/backend/data \
  --env HOST=127.0.0.1 \
  --env PORT=3000 \
  --env OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
  --env OPENAI_API_KEY=unused \
  --env ENABLE_OLLAMA_API=false \
  --env ENABLE_TITLE_GENERATION=false \
  --env ENABLE_TAGS_GENERATION=false \
  --env ENABLE_FOLLOW_UP_GENERATION=false \
  --env ENABLE_AUTOCOMPLETE_GENERATION=false \
  --env ENABLE_SEARCH_QUERY_GENERATION=false \
  --env ENABLE_RETRIEVAL_QUERY_GENERATION=false \
  ghcr.io/open-webui/open-webui:v0.14.0

echo "Open WebUI is starting at http://127.0.0.1:3000"
