
#!/usr/bin/env bash

# Locate the project root.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Remove inherited Python paths.
unset PYTHONPATH
unset PYTHONHOME

# Prevent external pytest plugin discovery.
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

# Activate the project virtual environment.
source "$PROJECT_ROOT/.venv/bin/activate"

echo "=================================="
echo "HUMODIFF environment activated"
echo "Project: $PROJECT_ROOT"
echo "Python : $(which python)"
echo "=================================="
