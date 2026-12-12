import locale


def use_utf8_for_text_io() -> None:
    """Make UTF-8 the default for text files and text-mode subprocess output.

    launchd starts the menu bar with no locale, and its launcher starts Python
    with Py_Initialize, which skips Python's own switch to UTF-8. Text then
    defaulted to ASCII and failed on the first non-ASCII byte, such as the
    curly apostrophe in a tailnet device named "…’s iPhone". Fixed here, not
    in the launcher: changing the launcher rebuilds and re-signs the app on
    every Mac, which revokes its Screen Recording permission.
    """
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        locale.setlocale(locale.LC_CTYPE, "UTF-8")
