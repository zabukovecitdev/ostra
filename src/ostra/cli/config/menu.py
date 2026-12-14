from ostra.cli.config.draft import SetupContext, SetupDraft
from ostra.cli.config.prompter import Choice, SetupCancelled
from ostra.cli.config.steps import (
    WALKTHROUGH_STEPS,
    SetupStep,
    choose_database,
    choose_folders,
    choose_indexing_settings,
    choose_model,
    configure_connection,
    describe_chunks,
    describe_folders,
    fit_chunk_size,
    run_steps,
    save_step,
)

MODEL = "model"
"""The menu value and the shortcut of ostra config that change the embedding model."""
FOLDERS = "folders"
"""The menu value and the shortcut of ostra config that change the folders."""
CHUNKS = "chunks"
"""The menu value and the shortcut of ostra config that change the chunk settings."""
DATABASE = "database"
"""The menu value and the shortcut of ostra config that change the database path."""
SETTING_SHORTCUTS = (MODEL, FOLDERS, CHUNKS, DATABASE)
"""The settings of the menu. Each one is also the shortcut of ostra config, such as ostra config model."""

WALK_THROUGH = "all"
"""The menu value that asks every setting again."""
SAVE_AND_EXIT = "save"
"""The menu value that goes to the save step."""
EXIT_WITHOUT_SAVING = "exit"
"""The menu value that stops the setup without saving."""
MENU_QUESTION = "What do you want to change?"
"""The question of the menu."""


def leave_without_saving(context: SetupContext) -> None:
    """Stop the setup without saving anything.

    Raises:
        SetupCancelled: Always.
    """
    raise SetupCancelled


MENU_ENTRIES: dict[str, tuple[SetupStep, ...]] = {
    MODEL: (choose_model, configure_connection, fit_chunk_size),
    FOLDERS: (choose_folders,),
    CHUNKS: (choose_indexing_settings,),
    DATABASE: (choose_database,),
    WALK_THROUGH: WALKTHROUGH_STEPS,
    SAVE_AND_EXIT: (),
    EXIT_WITHOUT_SAVING: (leave_without_saving,),
}
"""The steps that each menu value runs. Saving is not a step: run_menu asks the save step."""


def run_menu(context: SetupContext) -> None:
    """Ask what to change, run the steps of the answer, and repeat until the user chooses to save.

    Raises:
        SetupCancelled: When the user exits without saving or presses Ctrl-C.
    """
    while True:
        value = context.prompter.select(MENU_QUESTION, menu_choices(context.draft))
        if value == SAVE_AND_EXIT and save_step(context):
            return

        run_steps(MENU_ENTRIES[value], context)


def menu_choices(draft: SetupDraft) -> list[Choice]:
    """Offer each setting with its current value, so that the menu shows the answers so far."""
    folders = describe_folders(draft) + (" (with subfolders)" if draft.recursive else "")
    return [
        Choice(_row("Embedding model", draft.embedding_model), MODEL),
        Choice(_row("Folders", folders), FOLDERS),
        Choice(_row("Chunk settings", describe_chunks(draft)), CHUNKS),
        Choice(_row("Database", str(draft.database_path)), DATABASE),
        Choice("Walk through all settings", WALK_THROUGH),
        Choice("Save and exit", SAVE_AND_EXIT),
        Choice("Exit without saving", EXIT_WITHOUT_SAVING),
    ]


def _row(label: str, value: str) -> str:
    """Show a label and its value in one column, so that the values line up."""
    return f"{label:<20}{value}"
