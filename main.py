"""Entrypoint for the Miscrits Hunt & Catch Bot."""

from __future__ import annotations

from win_utils import enable_dpi_awareness


def main() -> None:
    # Must be called before creating any Tk windows or capturing screenshots.
    enable_dpi_awareness()
    from gui import launch_gui
    launch_gui()


if __name__ == "__main__":
    main()
