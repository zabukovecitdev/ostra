from collections.abc import Callable, Sequence

import questionary
from prompt_toolkit.input import Input
from prompt_toolkit.output import Output

from ostra.cli.init.prompter import Prompter, SetupCancelled, Validator
from ostra.types.cli import Choice


class QuestionaryPrompter(Prompter):
    """Ask the questions with questionary: arrow-key lists, path completion and inline validation."""

    def __init__(self, input: Input | None = None, output: Output | None = None) -> None:
        """Create the prompter.

        Args:
            input: The terminal input. None means the real terminal. Tests pass a pipe.
            output: The terminal output. None means the real terminal.
        """
        self._input = input
        self._output = output

    def text(self, message: str, default: str = "", validate: Validator | None = None) -> str:
        """Ask for a line of text."""
        question = questionary.text(
            message, default=default, validate=_adapt(validate), input=self._input, output=self._output
        )
        return str(_ask(question))

    def confirm(self, message: str, default: bool = True) -> bool:
        """Ask a yes or no question."""
        question = questionary.confirm(message, default=default, input=self._input, output=self._output)
        return bool(_ask(question))

    def select(self, message: str, choices: Sequence[Choice], default: str | None = None) -> str:
        """Let the user pick one choice with the arrow keys and return its value."""
        options = [
            questionary.Choice(choice.title, value=choice.value, description=choice.description or None)
            for choice in choices
        ]
        question = questionary.select(message, choices=options, default=default, input=self._input, output=self._output)
        return str(_ask(question))

    def path(self, message: str, default: str = "", validate: Validator | None = None) -> str:
        """Ask for a path with tab completion."""
        question = questionary.path(
            message, default=default, validate=_adapt(validate), input=self._input, output=self._output
        )
        return str(_ask(question))


def _ask(question: questionary.Question) -> object:
    """Ask the question and return the answer.

    Raises:
        SetupCancelled: When the user pressed Ctrl-C, which makes questionary return None.
    """
    answer = question.ask(kbi_msg="")
    if answer is None:
        raise SetupCancelled

    return answer


def _adapt(validate: Validator | None) -> Callable[[str], bool | str] | None:
    """Turn a validator that returns an error message or None into the form questionary expects."""
    if validate is None:
        return None

    def check(answer: str) -> bool | str:
        return validate(answer) or True

    return check
