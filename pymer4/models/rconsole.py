"""Capture of R's console output for the model classes."""

import rpy2.robjects as ro
from rpy2.rinterface_lib import callbacks

# R holds a warning back until its top-level call ends, which from Python is
# the start of the next R call, so the warning would reach whichever model
# calls R next. warn = 1 prints each warning as it occurs, during the call
# that raised it. A warn setting the user changed from R's default is kept.
ro.r("if (getOption('warn') == 0) options(warn = 1)")


class RConsole:
    """Mixin that routes R's console output and warnings into ``self.r_console``."""

    #: R's console output and warnings from the model's last method call; print them with ``.show_logs()``
    r_console: list[str]

    def _capture_r_output(self):
        """Send R's console output to this model and clear its captured messages.

        The rpy2 callbacks are global, so each method that captures R output points them at its own model first.
        """
        self.r_console = []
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
