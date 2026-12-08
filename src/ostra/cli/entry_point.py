import sys

INTERRUPTED_EXIT_STATUS = 130
"""The exit status of a program stopped by Ctrl-C: 128 plus the number of SIGINT, as shells report it."""

INTERRUPTED_MESSAGE = "Stopped."
"""The line that replaces the traceback of Ctrl-C."""


def run(argv: list[str] | None = None) -> None:
    """Run ostra, and end with a short message instead of a traceback when the user presses Ctrl-C.

    The command line modules are imported here, inside the handler, because a Ctrl-C can come while they load,
    which takes seconds on the first run after an install.

    Args:
        argv: Command line arguments without the program name. Read sys.argv when None.

    Raises:
        SystemExit: With status 130 after Ctrl-C.
    """
    try:
        from ostra.cli.main import main

        main(argv)
    except KeyboardInterrupt:
        print(f"\n{INTERRUPTED_MESSAGE}", file=sys.stderr)
        raise SystemExit(INTERRUPTED_EXIT_STATUS) from None


if __name__ == "__main__":
    run()
