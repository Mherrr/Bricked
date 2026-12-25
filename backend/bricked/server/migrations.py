"""Write a migration after changing the tables in ``db.py``.

    python -m bricked.server.migrations "add a column"
"""

import sys

from alembic import command
from alembic.config import Config

from .settings import ROOT

if __name__ == "__main__":
    config = Config()
    config.set_main_option("script_location", str(ROOT / "migrations"))
    command.revision(config, message=sys.argv[1], autogenerate=True)
