import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.ui import render_chat, setup_page  # noqa: E402

lang = setup_page("lung_chat")
render_chat("lung", lang)
