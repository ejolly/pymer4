"""Capture of R's console output for the model classes."""

from contextlib import contextmanager

import rpy2.robjects as ro
from rpy2.rinterface_lib import callbacks

# R holds a warning back until its top-level call ends, which from Python is
# the start of the next R call, so the warning would reach whichever model
# calls R next. warn = 1 prints each warning as it occurs, during the call
# that raised it. A warn setting the user changed from R's default is kept.
ro.r("if (getOption('warn') == 0) options(warn = 1)")

# R messages that stay in r_console but are not printed: lme4 warns on every glmer
# fit about the .hat column broom.mixed::augment() adds, which pymer4 does not use,
# and broom.mixed warns when it misplaces columns that tidystats.augment() restores
UNPRINTED_R_MESSAGES = (
    "the hat matrix may not make sense for GLMMs",
    "number of items to replace is not a multiple of replacement length",
)


def print_r_messages(messages):
    """Print captured R messages under an ``R messages:`` heading, leaving out those in ``UNPRINTED_R_MESSAGES``.

    Args:
        messages (list[str]): messages from a model's ``r_console``
    """
    shown = [
        message
        for message in messages
        if not any(text in message for text in UNPRINTED_R_MESSAGES)
    ]
    if shown:
        print("R messages: \n" + "\n".join(shown))


class RConsole:
    """Mixin that routes R's console output and warnings into ``self.r_console``."""

    #: R's console output and warnings from the model's last method call; print them with ``.show_logs()``
    r_console: list[str]

    # Where in r_console the messages of the last print_r_output() block sit,
    # as (start, end); None once the log is replaced
    _r_console_block = None

    def _capture_r_output(self):
        """Send R's console output to this model and clear its captured messages.

        The rpy2 callbacks are global, so each method that captures R output points them at its own model first.
        """
        self.r_console = []
        self._r_console_block = None
        self._route_r_output()

    def _route_r_output(self):
        """Send R's console output to this model, keeping its captured messages.

        Used by methods that call R but should neither clear nor print the log, e.g. ``predict()``.
        """
        callbacks.consolewrite_print = self._r_console_handler
        callbacks.consolewrite_warnerror = self._r_console_handler
        # Where this method's messages start in the log
        self._r_console_call_start = len(self.r_console)

    def _r_console_handler(self, msg):
        """Handle console messages from R.

        Args:
            msg (str): Message from R console
        """
        if not msg:
            return
        # R writes a message in pieces (a warning's header, then its text);
        # a piece that follows one without a final newline continues that entry
        if self.r_console and not self.r_console[-1].endswith("\n"):
            self.r_console[-1] += msg
        else:
            self.r_console.append(msg)
        # R can repeat a warning within one method, e.g. lme4's convergence
        # warning when lmerTest refits for Satterthwaite df; keep it once
        last = self.r_console[-1]
        call_start = getattr(self, "_r_console_call_start", 0)
        if last.endswith("\n") and last in self.r_console[call_start:-1]:
            self.r_console.pop()

    def _r_warnerror_handler(self, msg):
        """Handle warning and error messages from R, printing them in addition to saving.

        Args:
            msg (str): Warning or error message from R
        """
        if msg and msg not in self.r_console:
            self.r_console.append(msg)
            print(msg)

    def _r_print_handler(self, msg):
        """Handle print messages from R, saving them without printing.

        Args:
            msg (str): Print message from R
        """
        if msg and msg not in self.r_console:
            self.r_console.append(msg)

    def show_logs(self):
        """Show any captured messages and warnings from R.

        Prints all messages and warnings that have been captured from R during model fitting
        and analysis.
        """
        if self.r_console:
            messages = "\n".join(self.r_console)
            print(f"R messages: \n{messages}")

    def clear_logs(self):
        """Clear any captured messages and warnings from R.

        Resets the R console message buffer to empty.
        """
        self.r_console = []
        self._r_console_block = None


@contextmanager
def print_r_output(model, verbose=True):
    """Send R's console output during a block to ``model``'s log and print it once the block ends.

    For functions that call R on fitted models, such as ``mediate()`` and ``compare()``. The model keeps the log of its last fit: the block's messages are added after it and printed as ``@enable_logging`` prints a fit's, except those in ``UNPRINTED_R_MESSAGES``. The messages the previous block added to the log are removed first, so repeated calls do not pile them up. Nothing is printed if the block raises an error.

    Args:
        model (pymer4.models): the model whose ``r_console`` receives R's output
        verbose (bool, optional): whether to print the block's messages; they go to the log either way. Defaults to True
    """
    if model._r_console_block is not None:
        start, end = model._r_console_block
        del model.r_console[start:end]
    model._route_r_output()
    start = len(model.r_console)
    try:
        yield
    finally:
        model._r_console_block = (start, len(model.r_console))
    if verbose:
        print_r_messages(model.r_console[start:])
