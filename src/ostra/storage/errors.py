class ModelNotIndexedError(RuntimeError):
    """Report that nothing was indexed with the requested embedding model."""

    def __init__(self, model_id: str, indexed_model_ids: list[str]) -> None:
        indexed = ", ".join(indexed_model_ids) or "none"
        super().__init__(
            f"No index exists for the model {model_id}. Indexed models: {indexed}. "
            f"Run: ostra index (with the model {model_id} selected)."
        )
        self.model_id = model_id
        self.indexed_model_ids = indexed_model_ids


class ModelIndexMismatchError(RuntimeError):
    """Report that a stored index was built with other settings than the selected model has."""

    def __init__(self, model_id: str, stored_dimensions: int, expected_dimensions: int) -> None:
        super().__init__(
            f"The index of the model {model_id} does not match the model settings. "
            f"Stored dimensions: {stored_dimensions}. Expected dimensions: {expected_dimensions}. "
            "The model changed after the index was built. Use a new model ID or rebuild the index."
        )
        self.model_id = model_id
