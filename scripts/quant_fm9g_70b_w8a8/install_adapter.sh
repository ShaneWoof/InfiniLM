#!/bin/bash
# Install the FM-9G-70B adapter into the msmodelslim package of the active Python environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/msmodelslim_fm9g_adapter"

P="$(python3 -c 'import msmodelslim, os; print(os.path.dirname(msmodelslim.__file__))')"
BACKUP_DIR="${MSMODELS_LIM_BACKUP_DIR:-$P/backup_fm9g_adapter_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$BACKUP_DIR"
if [ -f "$P/config/config.ini" ]; then
    cp -a "$P/config/config.ini" "$BACKUP_DIR/config.ini.bak"
fi

rm -rf "$P/model/fm9g"
mkdir -p "$P/model/fm9g"
cp "$SRC/__init__.py" "$SRC/model_adapter.py" "$SRC/loader.py" "$P/model/fm9g/"

python3 - "$P/config/config.ini" <<'PY'
import sys
path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    s = f.read()
if "fm9g = " not in s:
    s = s.replace("[ModelAdapter]\n", "[ModelAdapter]\nfm9g = FM-9G-70B, FM9G_70B_SFT_MHA\n", 1)
if "fm9g = msmodelslim.model.fm9g.loader:Fm9gAdapterLoader" not in s:
    s = s.replace("[ModelAdapterEntryPoints]\n", "[ModelAdapterEntryPoints]\nfm9g = msmodelslim.model.fm9g.loader:Fm9gAdapterLoader\n", 1)
with open(path, "w", encoding="utf-8") as f:
    f.write(s)
print("updated", path)
PY

echo "FM-9G-70B adapter installed into $P/model/fm9g (config backup: $BACKUP_DIR/config.ini.bak)"
