#!/usr/bin/env bash
# Double-clickable macOS / Linux launcher for OCTolyzer.
# Step 1: Resolve repository root and place OS-specific launcher in root
# Step 2: Ensure uv is installed
# Step 3: Check and pull OCTolyzer code updates from GitHub (and self-update root launcher if changed)
# Step 4: Provision .venv with the newest compatible Python (if missing)
# Step 5: Sync requirements.txt into .venv
# Step 6: Launch `python -m gui.app`

set -euo pipefail

main() {
    # --- Step 1: Locate repository root & place OS launcher ---
    PROTOCOL_PENDING_FILE="$HOME/Library/Application Support/OCTolyzer/pending-protocol-uri"
    if [ "$#" -eq 0 ] && [ -f "$PROTOCOL_PENDING_FILE" ]; then
        PENDING_PROTOCOL_URI="$(cat "$PROTOCOL_PENDING_FILE" 2>/dev/null || true)"
        rm -f "$PROTOCOL_PENDING_FILE"
        if [[ "$PENDING_PROTOCOL_URI" == octolyzer://* ]]; then
            set -- "$PENDING_PROTOCOL_URI"
        fi
    fi

    local SCRIPT_DIR
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [ "$(basename "$SCRIPT_DIR")" = "launchers" ] && [ "$(basename "$(dirname "$SCRIPT_DIR")")" = "gui" ]; then
        REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    else
        REPO_ROOT="$SCRIPT_DIR"
    fi
    cd "$REPO_ROOT"

    if [ "$(uname -s)" = "Darwin" ]; then
        LAUNCHER_NAME="OCTolyzer.command"
        OTHER_LAUNCHERS=("$REPO_ROOT/OCTolyzer.sh" "$REPO_ROOT/OCTolyzer.bat")
    else
        LAUNCHER_NAME="OCTolyzer.sh"
        OTHER_LAUNCHERS=("$REPO_ROOT/OCTolyzer.command" "$REPO_ROOT/OCTolyzer.bat")
    fi
    TARGET_LAUNCHER="$REPO_ROOT/$LAUNCHER_NAME"
    TEMPLATE_LAUNCHER="$REPO_ROOT/gui/launchers/$LAUNCHER_NAME"

    if [ ! -f "$TARGET_LAUNCHER" ] && [ -f "$TEMPLATE_LAUNCHER" ]; then
        cp "$TEMPLATE_LAUNCHER" "$TARGET_LAUNCHER"
        chmod +x "$TARGET_LAUNCHER"
    fi
    rm -f "${OTHER_LAUNCHERS[@]}" 2>/dev/null || true

    # --- Step 2: Ensure uv is installed ---
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

    if ! command -v uv >/dev/null 2>&1; then
        echo "Installing uv (first-time setup)..."
        if command -v curl >/dev/null 2>&1; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
        elif command -v wget >/dev/null 2>&1; then
            wget -qO- https://astral.sh/uv/install.sh | sh
        else
            echo "Error: curl or wget is required to download uv." >&2
            read -r -p "Press Enter to close..." _
            exit 1
        fi
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi

    # --- Step 3: Check & pull OCTolyzer code updates first ---
    if [ "${OCTOLYZER_LAUNCHER_REEXEC:-0}" != "1" ]; then
        echo "Checking for OCTolyzer updates..."
        if [ -x ".venv/bin/python" ]; then
            .venv/bin/python -m gui.updater --code-only || true
        elif command -v python3 >/dev/null 2>&1; then
            python3 -m gui.updater --code-only || true
        elif [ -d ".git" ] && command -v git >/dev/null 2>&1; then
            if [ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
                git fetch --quiet origin main 2>/dev/null && git merge --ff-only origin/main 2>/dev/null || true
            fi
        fi

        # --- Step 3b: If the launcher template was updated, update root launcher & re-exec ---
        if [ -f "$TEMPLATE_LAUNCHER" ] && ! cmp -s "$TEMPLATE_LAUNCHER" "$TARGET_LAUNCHER"; then
            echo "Updating launcher script to latest version..."
            cp "$TEMPLATE_LAUNCHER" "$TARGET_LAUNCHER"
            chmod +x "$TARGET_LAUNCHER"
            OCTOLYZER_LAUNCHER_REEXEC=1 exec "$TARGET_LAUNCHER" "$@"
        fi
    fi

    # --- Step 4 & 5: Provision or self-heal .venv and sync requirements.txt ---
    BINARY_PKGS="torch,torchvision,numpy,scipy,matplotlib,opencv-python,scikit-image,scikit-learn,SimpleITK,numba,llvmlite,bottleneck,PySide6,pandas,Pillow"
    NEED_PROVISION=0

    if [ ! -x ".venv/bin/python" ]; then
        NEED_PROVISION=1
    else
        echo "Verifying OCTolyzer dependencies..."
        if ! uv pip install --python .venv/bin/python --only-binary "$BINARY_PKGS" --quiet -r requirements.txt >/dev/null 2>&1; then
            CURRENT_PY_VER="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "")"
            if [ -z "$CURRENT_PY_VER" ] || ! uv pip compile requirements.txt --python-version "$CURRENT_PY_VER" --only-binary "$BINARY_PKGS" --quiet >/dev/null 2>&1; then
                echo "Current Python ($CURRENT_PY_VER) is no longer compatible with updated requirements. Rebuilding environment..."
                NEED_PROVISION=1
            fi
        fi
    fi

    if [ "$NEED_PROVISION" -eq 1 ]; then
        echo "Selecting the latest Python version compatible with all dependencies..."
        SELECTED_PYTHON=""
        LOCKFILE="$(mktemp "${TMPDIR:-/tmp}/octolyzer-reqs.XXXXXX")"
        for PY_VER in 3.13 3.12 3.11; do
            if uv pip compile requirements.txt \
                --python-version "$PY_VER" \
                --only-binary "$BINARY_PKGS" \
                --quiet \
                --output-file "$LOCKFILE" >/dev/null 2>&1; then
                rm -rf .venv
                if uv venv .venv --python "$PY_VER" --python-preference managed; then
                    SELECTED_PYTHON="$PY_VER"
                    break
                fi
            fi
        done
        if [ -z "$SELECTED_PYTHON" ]; then
            rm -f "$LOCKFILE"
            if [ -x ".venv/bin/python" ]; then
                echo "Warning: Could not resolve updated requirements (offline?); continuing with existing environment."
            else
                echo "Error: Could not find a Python version compatible with all dependencies." >&2
                read -r -p "Press Enter to close..." _
                exit 1
            fi
        else
            echo "Installing OCTolyzer dependencies for Python $SELECTED_PYTHON (this may take a few minutes on first run)..."
            if ! uv pip install --python .venv/bin/python --only-binary "$BINARY_PKGS" -r "$LOCKFILE"; then
                rm -f "$LOCKFILE"
                rm -rf .venv
                echo "Error: Failed to install dependencies." >&2
                read -r -p "Press Enter to close..." _
                exit 1
            fi
            rm -f "$LOCKFILE"
        fi
    fi

    # --- Step 6: Launch protocol hand-off or GUI ---
    if [[ "${1:-}" == octolyzer://* ]]; then
        if [ "$(uname -s)" = "Darwin" ]; then
            PROTOCOL_LOG_DIR="$HOME/Library/Application Support/OCTolyzer"
        else
            PROTOCOL_LOG_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/octolyzer"
        fi
        mkdir -p "$PROTOCOL_LOG_DIR"
        nohup .venv/bin/python "$REPO_ROOT/gui/protocol.py" "$1" \
            >> "$PROTOCOL_LOG_DIR/protocol.log" 2>&1 &
        exit 0
    fi

    echo "Launching OCTolyzer GUI..."
    OCTOLYZER_UPDATED_ONCE=1 exec .venv/bin/python -m gui.app "$@"
}

main "$@"
