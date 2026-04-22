from __future__ import annotations

from app.config import ensure_storage, settings
from app.main import configure_logging
from app.core.application import MirabelApplication
from app.ui.desktop_app import DesktopApp


def main() -> None:
    configure_logging(settings.debug)
    settings.validate()
    ensure_storage(settings)
    app = MirabelApplication(settings)
    DesktopApp(app).run()


if __name__ == "__main__":
    main()
