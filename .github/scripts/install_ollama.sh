#!/bin/sh
# Install Ollama on a GitHub runner, wait until it answers, and pull a model.
# The service sometimes does not come up the first time, so it is restarted.
set -eu
curl -fsSL https://ollama.com/install.sh | sh
for attempt in 1 2 3 4; do
    if timeout 30 sh -c 'until ollama list >/dev/null 2>&1; do sleep 1; done'; then
        exec ollama pull "$1"
    fi
    echo "Ollama did not start (attempt $attempt), restarting it"
    sudo systemctl restart ollama || true
done
sudo journalctl -u ollama --no-pager | tail -30
exit 1
