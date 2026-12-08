import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Tests use a throwaway database and never call a paid LLM.
_tmp = tempfile.mkdtemp(prefix="metriclens-test-")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{Path(_tmp, 'test.db').as_posix()}")
os.environ["LLM_PROVIDER"] = "offline"
# Uploads and generated reports go to the temp dir too, never into the real data/ folder.
os.environ["UPLOAD_DIR"] = str(Path(_tmp, "uploads"))
os.environ["REPORTS_DIR"] = str(Path(_tmp, "reports"))
